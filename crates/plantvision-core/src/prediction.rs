use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Prediction {
    pub disease: String,
    pub confidence: f32,
}

pub(crate) fn prediction_from_scores(
    scores: &[f32],
    labels: &[String],
    scores_are_probabilities: bool,
) -> Result<Prediction, String> {
    if scores.len() != labels.len() {
        return Err(format!(
            "Model returned {} scores but {} labels are configured",
            scores.len(),
            labels.len()
        ));
    }

    if scores.is_empty() || scores.iter().any(|score| !score.is_finite()) {
        return Err("Model returned empty or non-finite scores".to_owned());
    }

    let probabilities = if scores_are_probabilities {
        if scores.iter().any(|score| !(0.0..=1.0).contains(score)) {
            return Err("Configured model probabilities must be between 0 and 1".to_owned());
        }
        let probability_sum: f32 = scores.iter().sum();
        if !probability_sum.is_finite() || (probability_sum - 1.0).abs() > 1.0e-3 {
            return Err("Configured model probabilities must sum to 1".to_owned());
        }
        scores.to_vec()
    } else {
        let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exponentials: Vec<f32> = scores
            .iter()
            .map(|score| (score - max_score).exp())
            .collect();
        let total: f32 = exponentials.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return Err("Model scores could not be converted to probabilities".to_owned());
        }
        exponentials
            .into_iter()
            .map(|value| value / total)
            .collect()
    };

    let (index, confidence) = probabilities
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .ok_or_else(|| "Model returned no class scores".to_owned())?;

    let disease = labels
        .get(index)
        .ok_or_else(|| "Prediction class has no matching label".to_owned())?
        .clone();

    Ok(Prediction {
        disease,
        confidence,
    })
}

#[cfg(test)]
mod tests {
    use super::prediction_from_scores;

    fn labels() -> Vec<String> {
        vec!["healthy".into(), "rust".into(), "blight".into()]
    }

    #[test]
    fn chooses_highest_logit_and_returns_softmax_confidence() {
        let prediction = prediction_from_scores(&[0.0, 3.0, 1.0], &labels(), false).unwrap();
        assert_eq!(prediction.disease, "rust");
        assert!(prediction.confidence > 0.8);
        assert!(prediction.confidence < 0.9);
    }

    #[test]
    fn accepts_probabilities_without_transforming_them() {
        let prediction = prediction_from_scores(&[0.1, 0.75, 0.15], &labels(), true).unwrap();
        assert_eq!(prediction.disease, "rust");
        assert_eq!(prediction.confidence, 0.75);
    }

    #[test]
    fn rejects_label_count_mismatches() {
        let error = prediction_from_scores(&[0.5, 0.5], &labels(), true).unwrap_err();
        assert!(error.contains("2 scores"));
    }

    #[test]
    fn rejects_probability_outputs_that_do_not_sum_to_one() {
        let error = prediction_from_scores(&[0.5, 0.5, 0.5], &labels(), true).unwrap_err();
        assert!(error.contains("sum to 1"));
    }
}
