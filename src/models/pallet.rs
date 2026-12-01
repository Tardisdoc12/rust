//--------------------------------------------------------------------------------------------------
// Filename: pallet.rs
// Author: Jean Anquetil
// Date: Monday 30/11/2026
//--------------------------------------------------------------------------------------------------

//! Palette = UN SEUL produit. Chaque détection est classée normalement (embedding + VLM), puis :
//!   - au moins un EAN non OOB  -> la palette prend cet EAN ;
//!   - plusieurs EAN différents -> celui qui revient le plus souvent ;
//!   - égalité                  -> celui dont une détection a la confiance la plus haute, puis la similarité la plus haute ;
//!   - aucun EAN (tout OOB)     -> OOB.

//--------------------------------------------------------------------------------------------------

/// Résultat de classification d'une détection.
#[derive(Debug, Clone, PartialEq)]
pub struct Item {
    pub label: String,
    /// confiance finale de la classification (sim si accepté par l'embedding, conf du VLM, proba après fusion)
    pub conf: f32,
    /// similarité embedding du meilleur candidat
    pub sim: f32,
}

/// Indice (dans `items`) de la détection représentante, et nombre de détections qui portent son label.
/// None si toutes les détections sont OOB (ou si `items` est vide).
pub fn vote(items: &[Item], oob: &str) -> Option<(usize, usize)> {
    let count = |l: &str| items.iter().filter(|i| i.label == l).count();
    let max_count = items.iter().filter(|i| i.label != oob).map(|i| count(&i.label)).max()?;
    // détections des labels les plus fréquents ; la meilleure (confiance, puis similarité) l'emporte, puis le plus petit indice
    items.iter().enumerate()
        .filter(|(_, i)| i.label != oob && count(&i.label) == max_count)
        .max_by(|(ia, a), (ib, b)| {
            a.conf.total_cmp(&b.conf)
                .then(a.sim.total_cmp(&b.sim))
                .then(ib.cmp(ia))
        })
        .map(|(i, _)| (i, max_count))
}

/// Coins (haut-gauche, haut-droit, bas-droit, bas-gauche), en pixels, du rectangle qui contient toutes les boîtes
/// (x1, y1, x2, y2). None si aucune boîte valide.
pub fn bbox_union_corners(boxes: &[(f32, f32, f32, f32)]) -> Option<[(f32, f32); 4]> {
    let valid: Vec<_> = boxes.iter().filter(|b| b.2 > b.0 && b.3 > b.1).collect();
    if valid.is_empty() { return None; }
    let x1 = valid.iter().map(|b| b.0).fold(f32::INFINITY, f32::min);
    let y1 = valid.iter().map(|b| b.1).fold(f32::INFINITY, f32::min);
    let x2 = valid.iter().map(|b| b.2).fold(f32::NEG_INFINITY, f32::max);
    let y2 = valid.iter().map(|b| b.3).fold(f32::NEG_INFINITY, f32::max);
    Some([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
}

/// (hauteur, largeur) d'un quadrilatère donné par ses 4 coins dans l'ordre (le plus souvent après homographie) :
/// moyenne des côtés opposés ; largeur = petit côté, hauteur = grand côté (convention de `get_real_size_from_homography`).
pub fn box_size(c: &[(f32, f32)]) -> Option<(f32, f32)> {
    if c.len() != 4 { return None; }
    let d = |a: (f32, f32), b: (f32, f32)| ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
    let side_a = 0.5 * (d(c[0], c[1]) + d(c[3], c[2]));
    let side_b = 0.5 * (d(c[1], c[2]) + d(c[0], c[3]));
    let (w, h) = (side_a.min(side_b), side_a.max(side_b));
    if w > 0.0 && w.is_finite() && h.is_finite() { Some((h, w)) } else { None }
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// Taille réelle de la palette : médiane (largeur, hauteur) des détections qui ont une taille (> 0).
/// (`get_real_size_from_homography` renvoie (0, 0) quand elle n'a pas pu mesurer.)
pub fn median_size(sizes: &[(f32, f32)]) -> Option<(f32, f32)> {
    let mut w: Vec<f32> = sizes.iter().filter(|s| s.0 > 0.0 && s.1 > 0.0).map(|s| s.0).collect();
    let mut h: Vec<f32> = sizes.iter().filter(|s| s.0 > 0.0 && s.1 > 0.0).map(|s| s.1).collect();
    if w.is_empty() { return None; }
    Some((median(&mut w), median(&mut h)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn it(label: &str, conf: f32, sim: f32) -> Item {
        Item { label: label.to_string(), conf, sim }
    }

    #[test]
    fn un_seul_ean_parmi_des_oob_gagne() {
        let v = [it("OOB", 0.6, 0.4), it("A", 0.7, 0.62), it("OOB", 0.5, 0.3), it("OOB", 0.6, 0.35)];
        assert_eq!(vote(&v, "OOB"), Some((1, 1)));
    }

    #[test]
    fn le_plus_frequent_gagne_meme_avec_moins_de_confiance() {
        let v = [it("A", 0.95, 0.9), it("B", 0.6, 0.5), it("B", 0.62, 0.52), it("B", 0.61, 0.5)];
        let (i, n) = vote(&v, "OOB").unwrap();
        assert_eq!(v[i].label, "B");
        assert_eq!(n, 3);
        assert_eq!(i, 2);                       // la meilleure détection de B
    }

    #[test]
    fn egalite_departagee_par_la_confiance() {
        let v = [it("A", 0.70, 0.9), it("B", 0.80, 0.5), it("A", 0.60, 0.8), it("B", 0.75, 0.4)];
        assert_eq!(vote(&v, "OOB"), Some((1, 2)));
    }

    #[test]
    fn egalite_de_confiance_departagee_par_la_similarite() {
        let v = [it("A", 0.80, 0.61), it("B", 0.80, 0.70)];
        assert_eq!(vote(&v, "OOB"), Some((1, 1)));
    }

    #[test]
    fn egalite_parfaite_premier_indice() {
        let v = [it("A", 0.8, 0.7), it("B", 0.8, 0.7)];
        assert_eq!(vote(&v, "OOB"), Some((0, 1)));
    }

    #[test]
    fn les_oob_ne_comptent_pas_meme_majoritaires() {
        let v = [it("OOB", 0.9, 0.9), it("OOB", 0.9, 0.9), it("OOB", 0.9, 0.9), it("A", 0.3, 0.3)];
        assert_eq!(vote(&v, "OOB"), Some((3, 1)));
    }

    #[test]
    fn tout_oob_ou_vide() {
        assert_eq!(vote(&[it("OOB", 0.9, 0.2), it("OOB", 0.8, 0.2)], "OOB"), None);
        assert_eq!(vote(&[], "OOB"), None);
    }

    #[test]
    fn taille_mediane_ignore_les_mesures_nulles_et_aberrantes() {
        let s = [(10.0, 20.0), (0.0, 0.0), (10.4, 20.2), (30.0, 60.0), (10.2, 19.8)];
        let (w, h) = median_size(&s).unwrap();
        assert!((w - 10.3).abs() < 1e-5 && (h - 20.1).abs() < 1e-5, "{w} {h}");
        assert_eq!(median_size(&[(0.0, 0.0)]), None);
    }

    #[test]
    fn union_des_boites_et_taille() {
        let boxes = [(100.0, 200.0, 400.0, 700.0), (420.0, 200.0, 720.0, 700.0), (100.0, 720.0, 400.0, 1220.0), (0.0, 0.0, 0.0, 0.0)];
        let c = bbox_union_corners(&boxes).unwrap();
        assert_eq!(c, [(100.0, 200.0), (720.0, 200.0), (720.0, 1220.0), (100.0, 1220.0)]);
        // homographie jouet : 0.1 cm par pixel
        let real: Vec<(f32, f32)> = c.iter().map(|p| (p.0 * 0.1, p.1 * 0.1)).collect();
        let (h, w) = box_size(&real).unwrap();
        assert!((h - 102.0).abs() < 1e-3 && (w - 62.0).abs() < 1e-3, "{h} {w}");
        assert!(bbox_union_corners(&[(5.0, 5.0, 5.0, 9.0)]).is_none());
        assert!(box_size(&real[..3]).is_none());
    }
}

//--------------------------------------------------------------------------------------------------
// End of file
//--------------------------------------------------------------------------------------------------