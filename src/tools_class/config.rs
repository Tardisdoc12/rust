//--------------------------------------------------------------------------------------------------
// Filename: config.rs
// Author: Jean Anquetil
// Date: Wednesday 18/11/2026
//--------------------------------------------------------------------------------------------------

use serde::Deserialize;
use std::error::Error;
use std::fs::File;
use std::io::BufReader;

use crate::models::vlm::PairwiseParams;

//--------------------------------------------------------------------------------------------------

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Config {

    #[serde(default = "device_par_defaut")]
    pub device: String,

    // paths_of_all_models:

    // Chemin vers le modèle YOLO 26
    pub yolo_26_path: String,
    
    pub inceptionv3_path: String,
    pub efficientnetb2_path: String,
        
    // Chemin vers le modèle Florence
    pub florence_path: String,
    
    // Les différents fichiers de modèles pour SAM2
    pub sam2_path_encoder: String,
    pub sam2_path_decoder: String,

    #[serde(default = "inception_born_sup_par_defaut")]
    pub inception_born_sup: f32,
    #[serde(default = "inception_born_inf_par_defaut")]
    pub inception_born_inf: f32,
    #[serde(default = "efficientnet_born_sup_par_defaut")]
    pub efficientnet_born_sup: f32,
    #[serde(default = "efficientnet_born_inf_par_defaut")]
    pub efficientnet_born_inf: f32,
    #[serde(default = "efficientnet_temperature_par_defaut")]
    pub efficientnet_temperature: f32,
    #[serde(default = "efficientnet_energy_threshold_par_defaut")]
    pub efficientnet_energy_threshold: f32,
    #[serde(default = "efficientnet_score_recuperation_par_defaut")]
    pub efficientnet_score_recuperation: f32
}

//--------------------------------------------------------------------------------------------------

pub fn lire_config(chemin: &str) -> Result<Config, Box<dyn Error>> {
    // 1. Ouvrir le fichier
    let fichier = File::open(chemin)?;
    // 2. Créer un lecteur tampon (buffer) pour optimiser la lecture
    let lecteur = BufReader::new(fichier);
    // 3. Désérialiser directement depuis le lecteur
    let config: Config = serde_json::from_reader(lecteur)?;
    
    Ok(config)
}

//--------------------------------------------------------------------------------------------------

// Valeurs par défaut pour les différents paramètres de configuration

fn device_par_defaut() -> String {
    "cuda".to_string()
}

fn inception_born_sup_par_defaut() -> f32 {
    0.996
}

fn inception_born_inf_par_defaut() -> f32 {
    0.57
}

fn efficientnet_born_sup_par_defaut() -> f32 {
    0.23
}

fn efficientnet_born_inf_par_defaut() -> f32 {
    0.0
}

fn efficientnet_temperature_par_defaut() -> f32 {
    -3.0
}

fn efficientnet_energy_threshold_par_defaut() -> f32 {
    -5.0
}

fn efficientnet_score_recuperation_par_defaut() -> f32 {
    0.5
}

//--------------------------------------------------------------------------------------------------
// END OF FILE
//--------------------------------------------------------------------------------------------------