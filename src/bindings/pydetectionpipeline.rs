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
use crate::models::pallet::Item;
use crate::models::{
    tiled_yolo_26::{TiledYOLO26, TiledConfig},
    sam2::Sam2Processor,
    qwen_onnx::QwenOnnx,
    vlm::{Vlm, OOB, decide_pairwise},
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

/// Comme `nearest_object`, mais seulement parmi les objets situés AU-DESSUS de l'étiquette (centre plus haut dans
/// l'image : y relatif plus petit). Une étiquette de rayon se trouve sous son produit. None si rien au-dessus.
fn nearest_object_above(objects: &[(usize, (f32, f32))], label_center: (f32, f32)) -> Option<usize> {
    let above: Vec<(usize, (f32, f32))> = objects.iter().copied().filter(|o| o.1 .1 < label_center.1).collect();
    nearest_object(&above, label_center)
}

const REFERENCE_REAL_CM: f32 = 10.0;

/// DEBUG : avec la variable d'environnement DEBUG_CROPS=<dossier>, écrit chaque crop produit envoyé à l'embedder
/// (crop_0000.png, ...) et logue sa taille et son nombre de canaux. Sans la variable : ne fait rien.
fn dump_crop(m: &Mat) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    let Ok(dir) = std::env::var("DEBUG_CROPS") else { return };
    let n = N.fetch_add(1, Ordering::Relaxed);
    let path = format!("{dir}/crop_{n:04}.png");
    eprintln!("[debug] crop {n} : {}x{}, {} canaux -> {path}", m.cols(), m.rows(), m.channels());
    if let Err(e) = opencv::imgcodecs::imwrite(&path, m, &opencv::core::Vector::<i32>::new()) {
        eprintln!("[debug] écriture impossible : {e}");
    }
}

//--------------------------------------------------------------------------------------------------

#[pyclass(name = "DetectionPipeline")]
pub struct PyDetectionPipeline {
    config: Config,
    processor_yolo: Mutex<Processor<TiledYOLO26>>,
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
            let h_yolo = scope.spawn(|| Processor::new(TiledYOLO26::with_config(TiledConfig {
                overlap: 0.3,
                conf: 0.30,
                scales: vec![1.0, 0.5],
                merge: MergeConfig { class_groups: vec![vec![1, 2, 3, 4]], ..Default::default() },
                ..Default::default()
            }), &config.yolo_26_path, &config.device));
            // let h_yolo = scope.spawn(|| Processor::new(YOLO26::new(), &config.yolo_26_path, &config.device));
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
        // Palette (UN SEUL produit) : avec au moins 2 produits, on classe chaque détection, puis on vote (voir pallet.rs) :
        // au moins un EAN non OOB -> la palette prend le plus fréquent (égalité : confiance puis similarité).
        let pallet_mode = is_pallet
            && vec_detections.iter().filter(|d| matches!(d.categorie, DetectionClass::Produit)).count() >= 2;
        let mut pallet_items: Vec<(usize, Item)> = Vec::new();   // (indice dans vec_detections, résultat de sa classification)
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
                        // palette : classification normale, mais sans resolver (une seule fois, sur la représentante)
                        let sim = self.classify_raw(detection);
                        pallet_items.push((det_i, Item { label: detection.label.clone(), conf: detection.score, sim }));
                    } else {
                        self.classify_produit_or_oob(detection);
                    }
                }
                DetectionClass::Etiquette => {
                    if let Err(e) = self.classify_etiquette(detection) {
                        eprintln!("[etiquette] {e:#}");
                    }
                    match nearest_object_above(&objects, detection.bbox.center_rel()) {
                        Some(idx) => assignments.push((idx, detection.price)),
                        None => eprintln!("[etiquette] prix {} : aucun produit au-dessus de l'étiquette, non attribué", detection.price),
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
            pallet_rep = Some(self.resolve_pallet(&mut vec_detections, &pallet_items));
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

    /// Renvoie la similarité embedding du meilleur candidat.
    fn classify_produit(&self, detection: &mut Detection) ->  Result<f32, Box<dyn std::error::Error>> {
        let gate = Gate { 
            accept_sim: self.config.accept_sim,
            accept_margin: self.config.accept_margin,
            reject_sim: self.config.reject_sim,
            cand_margin: self.config.cand_margin
        };
        dump_crop(&detection.mask.mat);
        let route = self.identifier.lock().unwrap().route(&detection.mask.mat, &gate, self.number_photos_candidates_for_vlm)?;
        match route {
            Route::Accept { ean, name: _, sim, .. } => {
                detection.label = ean.clone();
                detection.score = sim;
                Ok(sim)
            },
            Route::Reject { sim } => {
                detection.label = "OOB".to_string();
                detection.score = 1.0 - sim;
                Ok(sim)
            },
            Route::Ask { cands, sims, sim, margin } => {
                if self.config.pairwise.enabled {
                    return self.classify_pairwise(detection, &cands, &sims, sim);
                }
                let r = self.vlm.lock().unwrap().process_product(&detection.mask.mat, &cands)?;
                {   // réponse BRUTE du VLM (avant fusion avec les embeddings), triée
                    let mut pv: Vec<(&String, &f32)> = r.probs.iter().collect();
                    pv.sort_by(|a, b| b.1.total_cmp(a.1));
                    println!("[vlm brut] sim {sim:.3} | {} (conf {:.2}, accord {}) | {}", r.ean.as_deref().unwrap_or("OOB"), r.conf, r.agree,
                        pv.iter().map(|(k, v)| format!("{k}: {v:.2}")).collect::<Vec<_>>().join(", "));
                }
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
                    return Ok(sim);
                }

                let why = if !agree_ok { "VLM incohérent entre ordres".to_string() } else { format!("VLM peu confiant ({:.2})", r.conf) };

                // 2) VLM hésitant, pas de fusion : on garde l'embedding top-1
                if d.fuse_w <= 0.0 {
                    detection.label = cands[0].ean.clone();
                    detection.score = sim;
                    println!("VLM incertain ({why}) : embedding conservé {} [sim {sim:.3}]", detection.label);
                    return Ok(sim);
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
                    return Ok(sim);
                }
                let (w, p) = fused.iter().max_by(|a, b| a.1.total_cmp(&b.1)).map(|(k, v)| (k.clone(), v / tot)).unwrap();
                detection.label = w.clone();
                detection.score = p;
                println!("VLM fusion : {w} ({p:.2}) [{why} ; sim {sim:.3}, écart {margin:.3}] {}",
                    fused.iter().map(|(k, v)| format!("{k}: {:.2}", v / tot)).collect::<Vec<_>>().join(", "));
                Ok(sim)
            }
        }
    }

    /// Mode paire : une question Oui/Non par candidat (voir vlm.rs). Meilleur P(oui) sous le seuil => OOB ;
    /// plusieurs « oui » proches => départagés par les similarités embedding. Renvoie la similarité top-1.
    fn classify_pairwise(&self, detection: &mut Detection, cands: &[crate::models::vlm::Candidate], sims: &[f32], sim: f32)
        -> Result<f32, Box<dyn std::error::Error>>
    {
        let scores = self.vlm.lock().unwrap().process_pairwise(&detection.mask.mat, cands)?;
        let mut sorted: Vec<&(String, f32)> = scores.iter().collect();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
        let sims_v: Vec<(String, f32)> = cands.iter().zip(sims).map(|(c, &s)| (c.ean.clone(), s)).collect();
        let cfg = &self.config.pairwise;
        let d = Decision::default();
        let v = decide_pairwise(&scores, &sims_v, cfg.threshold, cfg.margin, d.fuse_w, d.fuse_t, cfg.min_sim, cfg.tie_gap);
        detection.label = v.ean.clone().unwrap_or_else(|| OOB.to_string());
        detection.score = v.conf;
        println!("[vlm paire] {} (conf {:.2}) [{} ; sim {sim:.3}] P(oui) : {}", detection.label, v.conf, v.why,
            sorted.iter().map(|(k, p)| format!("{k}: {p:.2}")).collect::<Vec<_>>().join(", "));
        Ok(sim)
    }

    /// Classification détection par détection, avec repli OOB (jamais de "Product" en base).
    fn classify_produit_or_oob(&self, detection: &mut Detection) {
        self.classify_raw(detection);
        self.resolver.resolve(detection);
    }

    /// Comme `classify_produit_or_oob` mais sans resolver ; renvoie la similarité embedding (0 en cas d'échec).
    fn classify_raw(&self, detection: &mut Detection) -> f32 {
        match self.classify_produit(detection) {
            Ok(sim) => sim,
            Err(e) => {
                eprintln!("[produit] classification échouée : {e}");
                detection.label = "OOB".to_string();
                detection.score = 0.0;
                0.0
            }
        }
    }

    /// Palette = UN SEUL produit : vote sur les détections déjà classées (voir pallet.rs). Seule la détection
    /// représentante est gardée (label, score, taille médiane) ; `keep_single_product` supprimera les autres.
    /// Renvoie l'indice de cette détection dans `dets`.
    fn resolve_pallet(&self, dets: &mut [Detection], items: &[(usize, Item)]) -> usize {
        use crate::models::pallet::{median_size, vote};
        let list: Vec<Item> = items.iter().map(|(_, it)| it.clone()).collect();
        let n = list.len();
        let (rep, summary) = match vote(&list, OOB) {
            Some((k, count)) => (
                items[k].0,
                format!("{} ({count}/{n} détections, conf {:.2}, sim {:.3})", list[k].label, list[k].conf, list[k].sim),
            ),
            None => {
                // tout OOB : on garde la détection la plus confiante
                let k = (0..n).max_by(|&a, &b| list[a].conf.total_cmp(&list[b].conf).then(b.cmp(&a))).unwrap_or(0);
                (items[k].0, format!("OOB (aucun EAN reconnu sur {n} détections)"))
            }
        };
        let prod: Vec<usize> = dets.iter().enumerate()
            .filter(|(_, d)| matches!(d.categorie, DetectionClass::Produit)).map(|(i, _)| i).collect();
        let size = median_size(&prod.iter().map(|&i| (dets[i].width_cm, dets[i].height_cm)).collect::<Vec<_>>());
        println!("[palette] résultat : {summary}");
        let d = &mut dets[rep];                                   // label et score sont déjà ceux de sa classification
        if let Some((w, h)) = size {
            d.set_size(w, h);
        }
        self.resolver.resolve(d);                                 // une seule fois (pas une par détection)
        rep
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