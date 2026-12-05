//--------------------------------------------------------------------------------------------------
// Filename: pil_resize.rs
// Author: Jean Anquetil
// Date: Saturday 05/12/2026
//--------------------------------------------------------------------------------------------------

/// Noyau bicubique de PIL (a = -0.5).
fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Coefficients 1D (comme precompute_coeffs de PIL) : pour chaque pixel de sortie, (xmin, poids normalisés).
fn coeffs(in_size: usize, out_size: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ss = 1.0 / filterscale;
    (0..out_size)
        .map(|xx| {
            let center = (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = (((center + support + 0.5) as i64).min(in_size as i64)).max(xmin as i64 + 1) as usize;
            let mut w: Vec<f64> = (0..xmax - xmin)
                .map(|x| bicubic((x as f64 + xmin as f64 - center + 0.5) * ss))
                .collect();
            let s: f64 = w.iter().sum();
            if s != 0.0 {
                w.iter_mut().for_each(|v| *v /= s);
            }
            (xmin, w)
        })
        .collect()
}

#[inline]
fn to_u8(v: f64) -> u8 {
    (v + 0.5).floor().clamp(0.0, 255.0) as u8
}

/// `src` : HWC, 3 canaux u8 (taille w*h*3). Retourne HWC u8 (ow*oh*3).
/// Comme PIL : passe horizontale d'abord (arrondie en u8), puis passe verticale.
pub fn resize_bicubic_aa_rgb(src: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    assert_eq!(src.len(), w * h * 3);
    // passe horizontale : (w,h) -> (ow,h)
    let cx = coeffs(w, ow);
    let mut tmp = vec![0u8; ow * h * 3];
    for y in 0..h {
        let row = &src[y * w * 3..(y + 1) * w * 3];
        for (x, (xmin, ws)) in cx.iter().enumerate() {
            let mut acc = [0f64; 3];
            for (k, wk) in ws.iter().enumerate() {
                let p = (xmin + k) * 3;
                acc[0] += wk * row[p] as f64;
                acc[1] += wk * row[p + 1] as f64;
                acc[2] += wk * row[p + 2] as f64;
            }
            let o = (y * ow + x) * 3;
            tmp[o] = to_u8(acc[0]);
            tmp[o + 1] = to_u8(acc[1]);
            tmp[o + 2] = to_u8(acc[2]);
        }
    }
    // passe verticale : (ow,h) -> (ow,oh)
    let cy = coeffs(h, oh);
    let mut out = vec![0u8; ow * oh * 3];
    for (y, (ymin, ws)) in cy.iter().enumerate() {
        for x in 0..ow {
            let mut acc = [0f64; 3];
            for (k, wk) in ws.iter().enumerate() {
                let p = ((ymin + k) * ow + x) * 3;
                acc[0] += wk * tmp[p] as f64;
                acc[1] += wk * tmp[p + 1] as f64;
                acc[2] += wk * tmp[p + 2] as f64;
            }
            let o = (y * ow + x) * 3;
            out[o] = to_u8(acc[0]);
            out[o + 1] = to_u8(acc[1]);
            out[o + 2] = to_u8(acc[2]);
        }
    }
    out
}

/// RGB HWC u8 -> CHW f32, (x/127.5 - 1) = (x/255 - 0.5)/0.5.
pub fn to_chw_norm(rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
    let mut chw = vec![0f32; 3 * w * h];
    for i in 0..w * h {
        for c in 0..3 {
            chw[c * w * h + i] = rgb[i * 3 + c] as f32 / 127.5 - 1.0;
        }
    }
    chw
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identity_and_constant() {
        let src = vec![100u8; 10 * 7 * 3];
        let o = resize_bicubic_aa_rgb(&src, 10, 7, 224, 224);
        assert!(o.iter().all(|&v| v == 100));
        let s2: Vec<u8> = (0..224 * 224 * 3).map(|i| (i % 251) as u8).collect();
        assert_eq!(resize_bicubic_aa_rgb(&s2, 224, 224, 224, 224), s2);
    }
}

//--------------------------------------------------------------------------------------------------
// END OF FILE
//--------------------------------------------------------------------------------------------------