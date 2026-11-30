//--------------------------------------------------------------------------------------------------
// Filename: bindings/pydetectionpipeline.rs
//--------------------------------------------------------------------------------------------------

use std::sync::Mutex;
use std::thread;

use pyo3::prelude::*;
use pyo3::exceptions::PyRuntimeError;
use numpy::PyReadonlyArray3;
use opencv::core::Mat;
use opencv::prelude::MatTraitConst;
use tracing_subscriber::EnvFilter;

use crate::processor::processor::Processor;
use crate::models::model_core::ModelPipeline;
use crate::models::{
    tiled_yolo_26::{TiledYOLO26, TiledConfig},
    sam2::Sam2Processor,
    qwen_onnx::QwenOnnx,
    vlm::{Vlm, OOB},
    identifier::{Decision, Gate, Identifier, Route},
    florence::Florence,
    yolo26::YOLO26,
};
use crate::detections::{mask::Mask, detection_class::DetectionClass, detections::Detection};

use crate::functions_::positionnement::set_all_position;
use crate::functions_::tiled_merge::MergeConfig;
use crate::tools_class::config::{lire_config, Config};
use crate::tools_class::label_resolver::LabelResolver;
use crate::functions_::utils::compute_homography_from_reference;

//--------------------------------------------------------------------------------------------------

fn to_py_err(e: anyhow::Error) -> PyErr {
    PyRuntimeError::new_err(format!("{e:#}"))
}

fn process_locked<M: ModelPipeline>(
    processor: &Mutex<Processor<M>>,
    image: &Mat,
) -> anyhow::Result<M::Output> {
    processor
        .lock()
        .map_err(|_| anyhow::anyhow!("Mutex empoisonné (un thread a paniqué en tenant le verrou)"))?
        .process(image)
}

fn dist2(a: (f32, f32), b: (f32, f32)) -> f32 {
    let (dx, dy) = (a.0 - b.0, a.1 - b.1);
    dx * dx + dy * dy
}

fn nearest_object(objects: &[(usize, (f32, f32))], center: (f32, f32)) -> Option<usize> {
    objects
        .iter()
        .min_by(|a, b| dist2(a.1, center).total_cmp(&dist2(b.1, center)))
        .map(|&(i, _)| i)
}

const REFERENCE_REAL_CM: f32 = 10.0;

//--------------------------------------------------------------------------------------------------

#[pyclass(name = "DetectionPipeline")]
pub struct PyDetectionPipeline {
    config: Config,
    processor_yolo: Mutex<Processor<YOLO26>>,
    identifier: Mutex<Identifier>,
    number_photos_candidates_for_vlm: usize,
    vlm: Mutex<Vlm>,
    sam2_processor: Mutex<Sam2Processor>,
    florence: Mutex<Processor<Florence>>,
    resolver: LabelResolver,
}

#[pymethods]
impl PyDetectionPipeline {
    #[new]
    fn new(
        config_path: &str
    ) -> PyResult<Self> {
        let config = lire_config(config_path).map_err(|e| PyRuntimeError::new_err(format!("config {config_path}: {e}")))?;

        let resolver = LabelResolver::load().map_err(to_py_err)?;
        // Chargement des modèles EN PARALLÈLE (fichiers et sessions ONNX
        // indépendants, aucune synchronisation nécessaire entre eux).
        let filter = EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| EnvFilter::new("ort=warn"));
        let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();
        let result: anyhow::Result<_> = thread::scope(|scope| {
            // let h_yolo = scope.spawn(|| Processor::new(TiledYOLO26::with_config(TiledConfig {
            //     overlap: 0.3,
            //     conf: 0.30,
            //     scales: vec![1.0, 0.5],
            //     merge: MergeConfig { class_groups: vec![vec![1, 2, 3, 4]], ..Default::default() },
            //     ..Default::default()
            // }), &config.yolo_26_path, &config.device));
            let h_yolo = scope.spawn(|| Processor::new(YOLO26::new(), &config.yolo_26_path, &config.device));
            let h_sam2 = scope.spawn(|| -> anyhow::Result<Sam2Processor> {
                let mut sam2 = Sam2Processor::new();
                sam2.setup_model(&config.sam2_path_encoder, &config.sam2_path_decoder, &config.device)?;
                Ok(sam2)
            });
            let h_florence = scope.spawn(|| Processor::new(Florence::new(), &config.florence_path, &config.device));

            let h_embbed = scope.spawn(|| -> anyhow::Result<Identifier> {
                let mut ident = Identifier::new(&config.identifier_base_path, config.number_candidate)?;          // dossier avec meta.json + embeddings.npy
                ident.setup_model(&config.embedder_path, &config.device)?;
                Ok(ident)
            });

            let h_backend = scope.spawn(|| -> anyhow::Result<Vlm> {
                let backend = QwenOnnx::new(
                    &config.visual_path, &config.embed_path, &config.decoder_path,
                    &config.tokenizer_json, config.kv_heads, config.head_dim, config.tokens_per_second,
                    &config.device)?;
                let mut vlm = Vlm::new(Box::new(backend));
                vlm.perms = config.perms;
                vlm.early_conf = Some(config.early_conf);
                Ok(vlm)
            });

            Ok((
                h_yolo.join().map_err(|_| anyhow::anyhow!("thread yolo a paniqué"))??,
                h_sam2.join().map_err(|_| anyhow::anyhow!("thread sam2 a paniqué"))??,
                h_backend.join().map_err(|_| anyhow::anyhow!("thread backend a paniqué"))??,
                h_embbed.join().map_err(|_| anyhow::anyhow!("thread embedder a paniqué"))??,
                h_florence.join().map_err(|_| anyhow::anyhow!("thread florence a paniqué"))??,
            ))
        });

        let (
            processor_yolo,
            sam2_processor,
            backend,
            identifier,
            florence
        ) = result.map_err(to_py_err)?;

        Ok(Self {
            processor_yolo: Mutex::new(processor_yolo),
            sam2_processor: Mutex::new(sam2_processor),
            vlm: Mutex::new(backend),
            identifier: Mutex::new(identifier),
            florence: Mutex::new(florence),
            config: config.clone(),
            number_photos_candidates_for_vlm: config.number_photos_candidates_for_vlm,
            resolver,
        })
    }

    fn unload(&self) {
        let _ = self.processor_yolo.lock().map(|mut p| p.unload());
        let _ = self.sam2_processor.lock().map(|mut p| p.unload());
        let _ = self.identifier.lock().map(|mut i| i.unload());
        let _ = self.florence.lock().map(|mut f| f.unload());
    }

#[pyo3(signature = (image, is_pallet=false))]
    fn process(&self, image: PyReadonlyArray3<'_, u8>, is_pallet: bool) -> PyResult<Vec<Detection>> {
        let mut image_rust = Mask::new();
        image_rust.setup_from_python(image)?;
       
        // --- Étape 1 : détection principale
        
        let mut vec_detections = process_locked(&self.processor_yolo, &image_rust.mat)
            .map_err(to_py_err)?;

        let has_ref = vec_detections.iter().any(|d| matches!(d.categorie, DetectionClass::Reference));
        if has_ref {
            self.sam2_processor
                .lock()
                .map_err(|_| PyRuntimeError::new_err("Mutex SAM2 empoisonné"))?
                .set_image(&image_rust.mat)
                .map_err(to_py_err)?;
        }

        let mut homography: Option<Mat> = None;
        let mut objects: Vec<(usize, (f32, f32))> = Vec::new();
        let mut number_etiquette: i8 = 0;
        let mut has_ref : bool = false;
        // Palette (UN SEUL produit) : avec au moins 2 produits, on ne les classe pas un par un. On pool leurs embeddings
        // et on décide une seule fois pour toute la palette. Un seul produit : comportement normal.
        let pallet_mode = is_pallet
            && vec_detections.iter().filter(|d| matches!(d.categorie, DetectionClass::Produit)).count() >= 2;
        let mut pallet_owners: Vec<usize> = Vec::new();    // indice de la détection dans vec_detections
        let mut pallet_bests: Vec<Vec<f32>> = Vec::new();  // sa meilleure similarité avec chaque EAN
        let mut pallet_rep: Option<usize> = None;          // la seule détection « produit » gardée à la fin

        for (i, detection) in vec_detections.iter_mut().enumerate() {
            match detection.categorie {
                DetectionClass::Reference => {
                    match self.classify_reference(detection) {
                        Ok(Some((h, _))) => homography = Some(h),
                        Ok(None) => eprintln!("[reference] homographie non trouvée"),
                        Err(e) => eprintln!("[reference] {e:#}"),
                    }
                    has_ref = true;
                }
                DetectionClass::Etiquette => {
                    number_etiquette += 1;
                    detection.label = "PL".to_string();
                    detection.master_product_id = self.resolver.get_master_product_id(&detection.label).unwrap_or_default();
                }
                DetectionClass::Publicity => {
                    detection.label = "AD".to_string();
                    detection.master_product_id = self.resolver.get_master_product_id(&detection.label).unwrap_or_default();
                }
                DetectionClass::NoProduct => {
                    detection.label = "ES".to_string();
                    objects.push((i, detection.bbox.center_rel()));
                    detection.master_product_id = self.resolver.get_master_product_id(&detection.label).unwrap_or_default();
                }
                _ => objects.push((i, detection.bbox.center_rel())),
            }
        }
        if has_ref{
            let idx: Vec<usize> = vec_detections.iter().enumerate()
                .filter(|(_, d)| matches!(d.categorie, DetectionClass::Produit)).map(|(i, _)| i).collect();
                    let boxes: Vec<_> = idx.iter().map(|&i| vec_detections[i].bbox.xyxy()).collect();
                    match self.sam2_processor.lock().unwrap().predict_boxes(&boxes) {
                        Ok(masks) => for (&i, m) in idx.iter().zip(masks) {
                            vec_detections[i].mask._mat_bin = m._mat_bin;
                            if let Some(h) = homography.as_ref() {
                                match vec_detections[i].get_real_size_from_homography(h) {
                                    Ok((w, hh)) => vec_detections[i].set_size(w, hh),
                                    Err(e) => eprintln!("[taille] détection {i} : {e:#}"),
                                }
                            }
                        },
                        Err(e) => eprintln!("[produit] sam2: {e:#}"),
            }
        }

        // Palette + référence : dimensions réelles de la palette ENTIÈRE (hauteur, largeur) en cm.
        // Elles ne servent qu'à la fin, pour le suffixe du label (le resolver doit recevoir l'EAN seul).
        let pallet_dims: Option<(f32, f32)> = if pallet_mode {
            match homography.as_ref() {
                None => {
                    // has_ref (version locale) = une détection « Reference » a été vue par YOLO
                    if has_ref {
                        println!("[palette] dimensions : référence détectée mais homographie non calculée (voir [reference] plus haut)");
                    } else {
                        println!("[palette] dimensions : aucune référence détectée par YOLO sur cette image");
                    }
                    None
                }
                Some(h) => match self.pallet_real_size(&vec_detections, h) {
                    Ok(Some(d)) => Some(d),
                    Ok(None) => {
                        println!("[palette] dimensions : aucune boîte produit valide");
                        None
                    }
                    Err(e) => {
                        eprintln!("[palette] dimensions : {e:#}");
                        None
                    }
                },
            }
        } else {
            None
        };

        let mut assignments: Vec<(usize, f32)> = Vec::new();
        for (det_i, detection) in vec_detections.iter_mut().enumerate() {
            match detection.categorie {
                DetectionClass::Produit => {
                    if pallet_mode {
                        // palette : on garde seulement les similarités ; la décision vient après la boucle
                        match self.embed_best(detection) {
                            Ok(b) => { pallet_owners.push(det_i); pallet_bests.push(b); }
                            Err(e) => eprintln!("[palette] embedding impossible : {e:#}"),
                        }
                    } else {
                        self.classify_produit_or_oob(detection);
                    }
                }
                DetectionClass::Etiquette => {
                    if let Err(e) = self.classify_etiquette(detection) {
                        eprintln!("[etiquette] {e:#}");
                    }
                    if let Some(idx) = nearest_object(&objects, detection.bbox.center_rel()) {
                        assignments.push((idx, detection.price));
                    }
                }
                DetectionClass::Publicity => {
                    if let Err(e) = self.classify_publicity(detection) {
                        eprintln!("[publicity] {e:#}");
                    }
                    if detection.price > 0.0 {
                        number_etiquette += 1;
                        if let Some(idx) = nearest_object(&objects, detection.bbox.center_rel()) {
                            assignments.push((idx, detection.price));
                        }
                    }
                }
                _ => {}
            }
        }

        if pallet_mode {
            if pallet_bests.is_empty() {
                // aucun embedding exploitable : on retombe sur la classification détection par détection
                for d in vec_detections.iter_mut().filter(|d| matches!(d.categorie, DetectionClass::Produit)) {
                    self.classify_produit_or_oob(d);
                }
            } else {
                pallet_rep = self.resolve_pallet(&mut vec_detections, &pallet_owners, &pallet_bests);
            }
        }

        for (idx, price) in assignments {
            vec_detections[idx].price = price;
        }
        if let Some(rep) = pallet_rep {
            self.keep_single_product(&mut vec_detections, rep);
        }
        if number_etiquette >= 2{
            set_all_position(&mut vec_detections);
        }
        // En dernier : le label devient "EAN (hh x ll)" (cm). Le resolver a déjà tourné sur l'EAN seul.
        if let (Some(_), Some((hh, ll))) = (pallet_rep, pallet_dims) {
            if let Some(d) = vec_detections.iter_mut().find(|d| matches!(d.categorie, DetectionClass::Produit)) {
                d.label = format!("{} ({:.0}x{:.0})", d.label, hh, ll);
                println!("[palette] dimensions : {hh:.0} x {ll:.0} cm -> {}", d.label);
            }
        }
        Ok(vec_detections)
    }
}

// Méthodes internes (pas exposées à Python) : dispatch par catégorie.
impl PyDetectionPipeline {
    fn predict_mask(&self, bbox: (f32, f32, f32, f32)) -> anyhow::Result<Mask> {
        self.sam2_processor
            .lock()
            .map_err(|_| anyhow::anyhow!("Mutex SAM2 empoisonné"))?
            .predict_box(bbox)
    }

    fn classify_produit(&self, detection: &mut Detection) ->  Result<(), Box<dyn std::error::Error>> {
        let gate = Gate { 
            accept_sim: self.config.accept_sim,
            accept_margin: self.config.accept_margin,
            reject_sim: self.config.reject_sim,
            cand_margin: self.config.cand_margin
        };
        match self.identifier.lock().unwrap().route(&detection.mask.mat, &gate, self.number_photos_candidates_for_vlm)? {
            Route::Accept { ean, name: _, sim, .. } => {
                detection.label = ean.clone();
                detection.score = sim;
            },
            Route::Reject { sim } => {
                detection.label = "OOB".to_string();
                detection.score = 1.0 - sim;
            },
            Route::Ask { cands, sims, sim, margin } => {
                let r = self.vlm.lock().unwrap().process_product(&detection.mask.mat, &cands)?;
                let d = Decision::default();
                let agree_ok = r.agree || !d.require_agree || r.n_ok < 2;

                // 1) VLM confiant et cohérent : on le suit (comme en Python)
                if r.conf >= d.min_conf && agree_ok {
                    match &r.ean {
                        Some(ean) => {
                            detection.label = ean.clone();
                            detection.score = r.conf;
                            println!("VLM : {ean} (conf {:.2}, ordres d'accord {}) [sim {sim:.3}, écart {margin:.3}]", r.conf, r.agree);
                        }
                        None => {
                            detection.label = "OOB".to_string();
                            detection.score = r.conf;
                            println!("VLM : aucun des candidats (OOB {:.2})", r.conf);
                        }
                    }
                    return Ok(());
                }

                let why = if !agree_ok { "VLM incohérent entre ordres".to_string() } else { format!("VLM peu confiant ({:.2})", r.conf) };

                // 2) VLM hésitant, pas de fusion : on garde l'embedding top-1
                if d.fuse_w <= 0.0 {
                    detection.label = cands[0].ean.clone();
                    detection.score = sim;
                    println!("VLM incertain ({why}) : embedding conservé {} [sim {sim:.3}]", detection.label);
                    return Ok(());
                }

                // 3) fusion VLM x embedding : score(c) = P_vlm(c) * exp(w * (sim(c) - sim_top1) / T)
                let mut fused: Vec<(String, f32)> = cands.iter().zip(&sims).map(|(c, &s)| {
                    let p = r.probs.get(&c.ean).copied().unwrap_or(0.0);
                    (c.ean.clone(), p * (d.fuse_w * (s - sim) / d.fuse_t).exp())
                }).collect();
                if let Some(&p_oob) = r.probs.get(OOB) {
                    let prior = match d.oob_sim {
                        Some(o) => (d.fuse_w * (o - sim) / d.fuse_t).exp(),
                        None => d.none_prior,
                    };
                    fused.push((OOB.to_string(), p_oob * prior));
                }
                let tot = fused.iter().map(|x| x.1).sum::<f32>();
                if !(tot > 0.0 && tot.is_finite()) {            // dégénéré : on garde l'embedding
                    detection.label = cands[0].ean.clone();
                    detection.score = sim;
                    return Ok(());
                }
                let (w, p) = fused.iter().max_by(|a, b| a.1.total_cmp(&b.1)).map(|(k, v)| (k.clone(), v / tot)).unwrap();
                detection.label = w.clone();
                detection.score = p;
                println!("VLM fusion : {w} ({p:.2}) [{why} ; sim {sim:.3}, écart {margin:.3}] {}",
                    fused.iter().map(|(k, v)| format!("{k}: {:.2}", v / tot)).collect::<Vec<_>>().join(", "));
            }
        }
        Ok(())
    }

    /// Classification détection par détection, avec repli OOB (jamais de "Product" en base).
    fn classify_produit_or_oob(&self, detection: &mut Detection) {
        if let Err(e) = self.classify_produit(detection) {
            eprintln!("[produit] classification échouée : {e}");
            detection.label = "OOB".to_string();
            detection.score = 0.0;
        }
        self.resolver.resolve(detection);
    }

    /// Palette : meilleure similarité du crop avec chaque EAN de la base (index = code EAN de Db).
    fn embed_best(&self, detection: &Detection) -> anyhow::Result<Vec<f32>> {
        use crate::models::model_core::ModelPipeline;
        let m = &detection.mask.mat;
        if m.empty() {
            anyhow::bail!("crop vide ({}x{})", m.cols(), m.rows());
        }
        let mut id = self.identifier.lock().map_err(|_| anyhow::anyhow!("Mutex Identifier empoisonné"))?;
        let x = id.preprocess(m)?;
        id.infer(&x)
    }

    /// Palette = UN SEUL produit : une décision pour toutes les détections `Produit` (voir pallet.rs). Seule la
    /// détection la plus représentative reçoit le résultat (label, score, taille médiane) ; `keep_single_product`
    /// supprimera les autres. Renvoie l'indice de cette détection (None : rien décidé, classement un par un).
    fn resolve_pallet(&self, dets: &mut [Detection], owners: &[usize], bests: &[Vec<f32>]) -> Option<usize> {
        use crate::models::pallet::{best_crop, decide, fuse, median_size, Fusion, Verdict};
        let params = &self.config.pallet;
        let Some(verdict) = decide(bests, params) else {
            eprintln!("[palette] similarités incohérentes : classement détection par détection");
            for d in dets.iter_mut().filter(|d| matches!(d.categorie, DetectionClass::Produit)) {
                self.classify_produit_or_oob(d);
            }
            return None;
        };
        // détection représentante : celle qui ressemble le plus au meilleur EAN de la palette
        let rep = owners[best_crop(bests, verdict.top_code())];
        let n = bests.len();

        let (label, score) = match verdict {
            Verdict::Accept { code, score } => {
                let ean = self.identifier.lock().unwrap().ean(code).to_string();
                println!("[palette] {n} produits -> {ean} (S = {score:.3}, sans VLM)");
                (ean, score)
            }
            Verdict::Reject { score, .. } => {
                println!("[palette] {n} produits -> OOB (S max = {score:.3}, sans VLM)");
                (OOB.to_string(), 1.0 - score)
            }
            Verdict::Ambiguous { codes, scores, score } => {
                let d = Decision::default();
                let eans: Vec<String> = {
                    let id = self.identifier.lock().unwrap();
                    codes.iter().map(|&c| id.ean(c).to_string()).collect()
                };
                // repli sans VLM exploitable : même idée qu'oob_sim ; un top-1 trop peu similaire n'est PAS accepté
                let repli = |s: f32| -> (String, f32) {
                    if d.oob_sim.map_or(true, |o| s >= o) { (eans[0].clone(), s) } else { (OOB.to_string(), 1.0 - s) }
                };
                match self.arbitrate_pallet(&dets[rep], &codes) {
                    Ok(Some(r)) => {
                        println!("[palette] VLM : {:?} (conf {:.2}, ordres d'accord {}, n_ok {}) [S = {score:.3}]",
                                 r.ean, r.conf, r.agree, r.n_ok);
                        let agree_ok = r.agree || !d.require_agree || r.n_ok < 2;
                        if r.conf >= d.min_conf && agree_ok {
                            (r.ean.clone().unwrap_or_else(|| OOB.to_string()), r.conf)
                        } else if d.fuse_w > 0.0 {
                            let cands: Vec<(String, f32)> = eans.iter().cloned().zip(scores.iter().copied()).collect();
                            let f = Fusion { w: d.fuse_w, t: d.fuse_t, oob_sim: d.oob_sim, none_prior: d.none_prior };
                            match fuse(&r.probs, &cands, OOB, &f) {
                                Some((l, p)) => {
                                    println!("[palette] VLM incertain : fusion VLM x embeddings -> {l} ({p:.2})");
                                    (l, p)
                                }
                                None => repli(score),
                            }
                        } else {
                            repli(score)
                        }
                    }
                    Ok(None) => repli(score),                              // VLM désactivé
                    Err(e) => {
                        eprintln!("[palette] arbitrage VLM impossible : {e:#}");
                        repli(score)
                    }
                }
            }
        };

        let prod: Vec<usize> = dets.iter().enumerate()
            .filter(|(_, d)| matches!(d.categorie, DetectionClass::Produit)).map(|(i, _)| i).collect();
        let size = median_size(&prod.iter().map(|&i| (dets[i].width_cm, dets[i].height_cm)).collect::<Vec<_>>());
        println!("[palette] résultat : {label} (score {score:.2}) sur {n} produits");
        let d = &mut dets[rep];
        d.label = label;
        d.score = score;
        if let Some((w, h)) = size {
            d.set_size(w, h);
        }
        self.resolver.resolve(d);                                          // une seule fois (pas une par détection)
        Some(rep)
    }

    /// Dimensions réelles (hauteur, largeur) en cm de la palette entière : rectangle qui contient les boîtes YOLO de
    /// tous les produits, dont les 4 coins passent par l'homographie de la référence (largeur = petit côté, hauteur =
    /// grand côté, comme `get_real_size_from_homography`). Ok(None) si aucune boîte valide.
    /// Approximation : les produits hors du plan de la référence (plus proches de l'objectif) sont un peu surestimés.
    fn pallet_real_size(&self, dets: &[Detection], h: &Mat) -> anyhow::Result<Option<(f32, f32)>> {
        use crate::models::pallet::{bbox_union_corners, box_size};
        let boxes: Vec<(f32, f32, f32, f32)> = dets.iter()
            .filter(|d| matches!(d.categorie, DetectionClass::Produit))
            .map(|d| d.bbox.xyxy())                       // pixels de l'image, comme pour SAM
            .collect();
        let Some(corners) = bbox_union_corners(&boxes) else { return Ok(None) };
        let real = Mask::perspective_transform_mat(&corners, h)?;
        Ok(box_size(&real))
    }

    /// On ne garde qu'UNE détection `Produit` (la représentante) ; les autres catégories sont conservées.
    /// Le prix posé sur un autre produit de la palette (étiquette la plus proche) est reporté sur la représentante.
    fn keep_single_product(&self, dets: &mut Vec<Detection>, rep: usize) {
        let price = dets.iter().enumerate()
            .filter(|(i, d)| *i != rep && matches!(d.categorie, DetectionClass::Produit))
            .map(|(_, d)| d.price).find(|p| *p > 0.0);
        if let Some(p) = price {
            if dets[rep].price <= 0.0 {
                dets[rep].price = p;
            }
        }
        let mut k = 0usize;
        dets.retain(|d| {
            let keep = k == rep || !matches!(d.categorie, DetectionClass::Produit);
            k += 1;
            keep
        });
    }

    /// Cas ambigu : UN appel VLM, sur la détection représentante, contre les meilleurs EAN de la palette.
    /// None si le VLM est désactivé (`use_vlm = false`).
    fn arbitrate_pallet(&self, det: &Detection, codes: &[usize]) -> anyhow::Result<Option<crate::models::vlm::VlmResult>> {
        if !self.config.pallet.use_vlm || codes.is_empty() {
            return Ok(None);
        }
        let cands = self.identifier.lock().map_err(|_| anyhow::anyhow!("Mutex Identifier empoisonné"))?
            .cands_for_crop(&det.mask.mat, codes, self.number_photos_candidates_for_vlm)?;
        let r = self.vlm.lock().map_err(|_| anyhow::anyhow!("Mutex VLM empoisonné"))?
            .process_product(&det.mask.mat, &cands)?;
        Ok(Some(r))
    }

    fn classify_etiquette(&self, detection: &mut Detection) -> anyhow::Result<()> {
        let m = &detection.mask.mat;
        if m.empty() {
            anyhow::bail!("crop vide ({}x{})", m.cols(), m.rows());
        }
        let result = process_locked(&self.florence, m)?;
        if result.price.is_none() {
            eprintln!("[florence] aucun prix extrait du crop {}x{}", m.cols(), m.rows());
            // si ton résultat Florence a un champ texte brut, affiche-le ici : c'est le plus parlant
        }
        detection.price = result.price.map(|p| p as f32).unwrap_or(0.0);
        Ok(())
    }

    /// Renvoie l'étiquette (prix) trouvée dans la publicité, si elle existe.
    fn classify_publicity(&self, detection: &mut Detection) -> anyhow::Result<()> {
        let m = &detection.mask.mat;
        if m.empty() {
            anyhow::bail!("crop vide ({}x{})", m.cols(), m.rows());
        }
        let result = process_locked(&self.florence, m)?;
        if result.price.is_none() {
            eprintln!("[florence] aucun prix extrait du crop {}x{}", m.cols(), m.rows());
            // si ton résultat Florence a un champ texte brut, affiche-le ici : c'est le plus parlant
        }
        detection.price = result.price.map(|p| p as f32).unwrap_or(0.0);
        Ok(())
    }

    fn classify_reference(&self, detection: &mut Detection) -> anyhow::Result<Option<(Mat, f32)>> {
        let mask = self.predict_mask(detection.bbox.xyxy())?;
        detection.mask._mat_bin = mask._mat_bin;
        compute_homography_from_reference(&detection.mask, REFERENCE_REAL_CM)
    }
}

//--------------------------------------------------------------------------------------------------
// End of file
//--------------------------------------------------------------------------------------------------