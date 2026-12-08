//--------------------------------------------------------------------------------------------------
// Filename: yolo_26.rs
// Author: Jean Anquetil
// Date: 2026-08-25
// Rôle    : détection YOLO26 (ONNX / ort) sur l'image ENTIÈRE, avec letterbox.
//           Même sortie que tiled_yolo_26.rs (toutes les détections au-dessus du seuil,
//           converties en BigDetection), mais sans découpage en tuiles.
//
// Principe :
//   1. preprocess  : letterbox de l'image complète -> tenseur 1 x 3 x IMAGE_SIZE x IMAGE_SIZE.
//   2. infer       : une seule passe ONNX.
//   3. postprocess : sortie end2end (rows x 6 : x1, y1, x2, y2, score, classe), seuil de confiance,
//                    remise dans le repère de l'image d'origine, suppression des boîtes imbriquées,
//                    puis conversion vers BigDetection (identique à TiledYOLO26).
//--------------------------------------------------------------------------------------------------

use std::str::FromStr;
use std::sync::Mutex;

use opencv::core::{Mat, Rect, Scalar, Size};
use opencv::imgproc;
use opencv::prelude::*;
use ort::session::Session;

use crate::detections::bbox::BBox;
use crate::detections::detection_class::DetectionClass;
use crate::detections::detections::Detection as BigDetection;
use crate::detections::mask::Mask;
use crate::functions_::setup_model_avec_cache::setup_model_avec_cache;
use crate::models::model_core::ModelPipeline;

//--------------------------------------------------------------------------------------------------

/// Taille d'entrée du modèle ONNX (l'export est à taille fixe : 640 comme TiledYOLO26,
/// à remettre à 320 si ton modèle a été exporté en 320).
const IMAGE_SIZE: i32 = 1024;
/// Couleur du letterbox (114 = standard Ultralytics).
const FILL: f64 = 114.0;
/// Seuil de confiance (même valeur par défaut que TiledConfig).
const CONF_THRESHOLD: f32 = 0.25;
/// Sortie YOLO26 end2end : x1, y1, x2, y2, score, classe.
const VALUES_PER_ROW: usize = 6;
/// Une boîte recouverte à plus de 70 % par une boîte plus grande est supprimée.
const NESTED_OVERLAP: f32 = 0.7;

#[derive(Debug, Clone)]
struct BoundingBox {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
}

#[derive(Debug, Clone)]
struct RawDetection {
    bbox: BoundingBox,
    score: f32,
    class_id: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct LetterboxInfo {
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
    pub original_width: f32,
    pub original_height: f32,
}

pub struct YOLO26 {
    session: Option<Session>,
    classes: Vec<String>,
    letterbox_info: Mutex<Option<LetterboxInfo>>,
    source_image: Mutex<Option<Mat>>,
}

pub fn crop_mat(image: &Mat, bbox: (i32, i32, i32, i32)) -> anyhow::Result<Mat> {
    let (x1, y1, x2, y2) = bbox;
    let largeur = image.cols();
    let hauteur = image.rows();

    let x1 = x1.max(0);
    let y1 = y1.max(0);
    let x2 = x2.min(largeur);
    let y2 = y2.min(hauteur);

    let rect = Rect::new(x1, y1, (x2 - x1).max(1), (y2 - y1).max(1));
    let roi = Mat::roi(image, rect)?;
    Ok(roi.try_clone()?)
}

/// BGR u8 (HWC) -> RGB f32 normalisé (CHW), identique à tiled_yolo_26.rs.
fn mat_to_tensor(bgr: &Mat) -> anyhow::Result<Vec<f32>> {
    let mut rgb = Mat::default();
    imgproc::cvt_color(bgr, &mut rgb, imgproc::COLOR_BGR2RGB, 0)?;

    let data: &[u8] = rgb.data_bytes()?;
    let hw = (rgb.rows() as usize) * (rgb.cols() as usize);

    let mut tensor = vec![0f32; 3 * hw];
    for (i, px) in data.chunks_exact(3).enumerate() {
        tensor[i] = px[0] as f32 / 255.0;
        tensor[hw + i] = px[1] as f32 / 255.0;
        tensor[2 * hw + i] = px[2] as f32 / 255.0;
    }
    Ok(tensor)
}

//--------------------------------------------------------------------------------------------------

impl YOLO26 {
    pub fn new() -> Self {
        YOLO26 {
            session: None,
            classes: Vec::new(),
            letterbox_info: Mutex::new(None),
            source_image: Mutex::new(None),
        }
    }

    /// Noms de classes du modèle.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    fn letterbox(&self, image: &Mat, target_size: i32) -> anyhow::Result<(Mat, LetterboxInfo)> {
        let original_width = image.cols() as f32;
        let original_height = image.rows() as f32;

        // Ratio unique (le plus petit des deux) pour ne jamais dépasser target_size
        let scale = (target_size as f32 / original_width)
            .min(target_size as f32 / original_height);

        let new_width = ((original_width * scale).round() as i32).clamp(1, target_size);
        let new_height = ((original_height * scale).round() as i32).clamp(1, target_size);

        // 1. Resize en conservant le ratio
        let mut resized = Mat::default();
        imgproc::resize(
            image, &mut resized,
            Size::new(new_width, new_height),
            0.0, 0.0, imgproc::INTER_LINEAR,
        )?;

        // 2. Padding pour centrer l'image dans le carré cible
        let top = (((target_size - new_height) as f32) / 2.0).round() as i32;
        let bottom = target_size - new_height - top;
        let left = (((target_size - new_width) as f32) / 2.0).round() as i32;
        let right = target_size - new_width - left;

        // 3. Padding gris (114,114,114 = standard Ultralytics)
        let mut padded = Mat::default();
        opencv::core::copy_make_border(
            &resized, &mut padded,
            top, bottom, left, right,
            opencv::core::BORDER_CONSTANT,
            Scalar::new(FILL, FILL, FILL, 0.0),
        )?;

        let info = LetterboxInfo {
            scale,
            pad_x: left as f32,
            pad_y: top as f32,
            original_width,
            original_height,
        };

        Ok((padded, info))
    }

    /// Remappe une bbox exprimée dans l'espace letterboxé (IMAGE_SIZE x IMAGE_SIZE)
    /// vers l'espace de l'image originale, avec clamp aux bords.
    fn unletterbox_bbox(&self, bbox: &BoundingBox, info: &LetterboxInfo) -> BoundingBox {
        let x1 = (bbox.x1 - info.pad_x) / info.scale;
        let y1 = (bbox.y1 - info.pad_y) / info.scale;
        let x2 = (bbox.x2 - info.pad_x) / info.scale;
        let y2 = (bbox.y2 - info.pad_y) / info.scale;

        BoundingBox {
            x1: x1.clamp(0.0, info.original_width),
            y1: y1.clamp(0.0, info.original_height),
            x2: x2.clamp(0.0, info.original_width),
            y2: y2.clamp(0.0, info.original_height),
        }
    }

    /// Supprime les boîtes recouvertes à plus de NESTED_OVERLAP par une boîte plus grande.
    fn filter_detections(&self, detections: Vec<RawDetection>) -> Vec<RawDetection> {
        let n = detections.len();
        if n <= 1 {
            return detections;
        }

        let mut keep = vec![true; n];

        for i in 0..n {
            if !keep[i] { continue; }
            for j in 0..n {
                if i == j || !keep[j] { continue; }

                let area_i = Self::box_area(&detections[i].bbox);
                let area_j = Self::box_area(&detections[j].bbox);
                if area_i <= 0.0 || area_j <= 0.0 { continue; }

                let inter = Self::intersection_area(&detections[i].bbox, &detections[j].bbox);
                if inter <= 0.0 { continue; }

                if inter / area_j > NESTED_OVERLAP && area_i > area_j {
                    keep[j] = false;
                }
            }
        }

        detections
            .into_iter()
            .zip(keep)
            .filter_map(|(d, k)| if k { Some(d) } else { None })
            .collect()
    }

    fn box_area(bbox: &BoundingBox) -> f32 {
        (bbox.x2 - bbox.x1).max(0.0) * (bbox.y2 - bbox.y1).max(0.0)
    }

    fn intersection_area(a: &BoundingBox, b: &BoundingBox) -> f32 {
        let width = (a.x2.min(b.x2) - a.x1.max(b.x1)).max(0.0);
        let height = (a.y2.min(b.y2) - a.y1.max(b.y1)).max(0.0);
        width * height
    }
}

impl ModelPipeline for YOLO26 {
    type Output = Vec<BigDetection>;

    fn setup_model(
        &mut self,
        model_path: &str,
        device: &str,
    ) -> anyhow::Result<()> {
        let session = setup_model_avec_cache(model_path, device)?;

        /*
        * Ultralytics exporte les noms de classes
        * dans les métadonnées du modèle.
        */
        let classes_str = {
            let metadata = session.metadata()?;

            let names = metadata.custom("names").filter(|s| !s.is_empty());
            let classes = metadata.custom("classes").filter(|s| !s.is_empty());

            names.or(classes)
                .ok_or_else(|| anyhow::anyhow!("Impossible de trouver les noms de classes dans les métadonnées ONNX"))?
        };

        let classes: Vec<String> = serde_json::from_str(&classes_str)?;

        self.classes = classes;
        self.session = Some(session);

        Ok(())
    }

    fn preprocess(&self, image: &Mat) -> anyhow::Result<Vec<f32>> {
        let (letterboxed, info) = self.letterbox(image, IMAGE_SIZE)?;
        *self.letterbox_info.lock().unwrap() = Some(info);
        *self.source_image.lock().unwrap() = Some(image.try_clone()?);

        mat_to_tensor(&letterboxed)
    }

    fn infer(
        &mut self,
        input: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Modèle non chargé, appelle setup_model d'abord"
                )
            })?;

        let input_tensor = ort::value::Value::from_array((
            [1, 3, IMAGE_SIZE, IMAGE_SIZE],
            input.to_vec(),
        ))?;

        let outputs = session.run(ort::inputs!["images" => input_tensor])?;
        let output_tensor = outputs[0].try_extract_tensor::<f32>()?;

        Ok(output_tensor.1.to_vec())
    }

    fn postprocess(&self, raw_output: &[f32]) -> anyhow::Result<Self::Output> {
        // Sortie YOLO26 end2end : rows x 6 (x1, y1, x2, y2, score, classe), dans l'espace letterboxé
        if raw_output.is_empty() || raw_output.len() % VALUES_PER_ROW != 0 {
            return Err(anyhow::anyhow!(
                "Sortie YOLO26 invalide : {} valeurs, attendu un multiple de {}",
                raw_output.len(), VALUES_PER_ROW
            ));
        }

        let info = self.letterbox_info.lock().unwrap()
            .ok_or_else(|| anyhow::anyhow!("letterbox_info absent, preprocess doit être appelé avant postprocess"))?;
        // .take() plutôt que .clone() : Mat n'implémente pas Clone (seulement try_clone)
        let source_image = self.source_image.lock().unwrap().take()
            .ok_or_else(|| anyhow::anyhow!("source_image absent, preprocess doit être appelé avant postprocess"))?;

        // 1. lignes brutes -> détections dans le repère de l'image originale
        let mut raw: Vec<RawDetection> = raw_output
            .chunks_exact(VALUES_PER_ROW)
            .filter(|r| r[4] >= CONF_THRESHOLD && r[5] >= 0.0)
            .map(|r| RawDetection {
                bbox: self.unletterbox_bbox(
                    &BoundingBox { x1: r[0], y1: r[1], x2: r[2], y2: r[3] }, &info),
                score: r[4],
                class_id: r[5] as usize,
            })
            .filter(|d| Self::box_area(&d.bbox) > 0.0)
            .collect();

        // 2. tri par confiance décroissante, puis suppression des boîtes imbriquées
        raw.sort_by(|a, b| b.score.total_cmp(&a.score));
        let raw = self.filter_detections(raw);

        // 3. conversion vers le type métier (identique à TiledYOLO26)
        let img_shape = (source_image.rows() as usize, source_image.cols() as usize);

        let detections: Vec<BigDetection> = raw
            .into_iter()
            .filter_map(|d| {
                let BoundingBox { x1, y1, x2, y2 } = d.bbox;

                let class_label = self.classes.get(d.class_id).cloned()
                    .unwrap_or_else(|| format!("class_{}", d.class_id));

                // Label inconnu de DetectionClass : on ignore cette détection
                // plutôt que de faire planter tout le batch.
                let categorie = DetectionClass::from_str(&class_label).ok()?;

                let bbox = BBox::new(x1, y1, x2, y2, img_shape);

                let cropped = crop_mat(
                    &source_image,
                    (x1 as i32, y1 as i32, x2 as i32, y2 as i32),
                ).ok()?;

                let mut mask = Mask::new();
                mask.setup_mat(cropped);

                let mut detection = BigDetection::new(categorie, bbox, mask, String::new());
                detection.set_prediction(d.score, class_label);

                Some(detection)
            })
            .collect();

        Ok(detections)
    }

    fn unload(&mut self) {
        self.session = None;
    }
}