# medical_data.py


DISEASES = {
    "pneumonia": [
        "fever",
        "cough",
        "elevated_wbc",
        "lung_inflammation",
        "difficulty_breathing",
        "chest_pain",
        "crackling_sounds_lungs"
    ],

    "tuberculosis": [
        "persistent_cough",
        "night_sweats",
        "weight_loss",
        "fever",
        "positive_sputum_test",
        "lung_lesions_xray",
        "hemoptysis"
    ],

    "asthma": [
        "wheezing",
        "shortness_of_breath",
        "chest_tightness",
        "cough",
        "reduced_peak_flow",
        "eosinophilia",
        "bronchial_hyperresponsiveness"
    ],

    "bronchitis": [
        "persistent_cough",
        "mucus_production",
        "fatigue",
        "mild_fever",
        "chest_discomfort",
        "wheezing",
        "normal_chest_xray"
    ],

    "influenza": [
        "fever",
        "body_aches",
        "fatigue",
        "cough",
        "positive_rapid_test",
        "headache",
        "sore_throat"
    ],

    "covid_19": [
        "fever",
        "cough",
        "loss_of_taste",
        "loss_of_smell",
        "positive_pcr_test",
        "fatigue",
        "shortness_of_breath"
    ],

    "chronic_obstructive_pulmonary_disease": [
        "chronic_cough",
        "shortness_of_breath",
        "wheezing",
        "reduced_fev1",
        "smoking_history",
        "mucus_production",
        "barrel_chest"
    ],

    "pulmonary_embolism": [
        "sudden_shortness_of_breath",
        "chest_pain",
        "rapid_heart_rate",
        "ct_shows_clot",
        "elevated_d_dimer",
        "hypoxemia",
        "coughing_blood"
    ],

    "pneumothorax": [
        "sudden_chest_pain",
        "shortness_of_breath",
        "decreased_breath_sounds",
        "chest_xray_shows_collapse",
        "rapid_heart_rate",
        "asymmetric_chest_movement",
        "subcutaneous_emphysema"
    ],
}

RESPIRATORY_DISEASES = {
    k: v for k, v in DISEASES.items()
    if k in {
        "pneumonia",
        "tuberculosis",
        "asthma",
        "bronchitis",
        "covid_19",
        "influenza",
        "chronic_obstructive_pulmonary_disease",
        "pneumothorax",
        "pulmonary_embolism",
    }
}
