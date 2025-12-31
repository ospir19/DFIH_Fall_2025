# =============================================================================
# HUMAN LIFE COURSE CVD SIMULATOR
# =============================================================================
# This simulator creates realistic synthetic patient data by modeling human
# lives over 20-60 years. Each person is an agent with evolving lifestyle
# habits, clinical measurements, and cumulative CVD risk.
#
# Unlike random synthetic data, this produces datasets where:
# - Features have meaningful relationships with CVD outcomes
# - Cumulative exposure (years of smoking) matters
# - Clinical measurements correlate realistically
# - ML models can find actual predictive patterns
#
# "Das Leben ist wie ein Fahrrad. Man muss sich vorwärts bewegen, um das
#  Gleichgewicht nicht zu verlieren." - Not a children's book, but fitting
#  for a life simulation! (Though Jim Knopf would approve of this journey)
# =============================================================================

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, List, Dict
import random

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)


@dataclass
class Human:
    """
    A simulated human agent that ages through life, accumulating CVD risk.

    Static traits (set at birth):
        - gender, family_history, genetic_risk_factor

    Dynamic traits (change over life):
        - lifestyle: smoking, exercise, diet, alcohol
        - clinical: bmi, blood_pressure, cholesterol, triglycerides, etc.
        - conditions: diabetes, has_cvd

    Tracking:
        - cumulative_smoking_years, cumulative_risk_score
    """

    # Identity
    id: int

    # Static traits (set at initialization)
    gender: str = ""
    family_history: bool = False
    genetic_risk_factor: float = 1.0  # Multiplier: 0.8 (protective) to 1.5 (high risk)

    # Age tracking
    age: int = 0
    start_age: int = 0
    years_simulated: int = 0

    # Lifestyle factors (can change over time)
    smoking: bool = False
    exercise_level: str = "Medium"  # Low, Medium, High
    diet_quality: str = "Medium"    # Poor, Medium, Good
    alcohol: str = "Low"            # None, Low, Medium, High
    sleep_hours: float = 7.0
    stress_level: str = "Medium"    # Low, Medium, High

    # Clinical measurements (drift with age and lifestyle)
    bmi: float = 25.0
    systolic_bp: float = 120.0
    diastolic_bp: float = 80.0
    cholesterol: float = 200.0
    triglycerides: float = 150.0
    fasting_glucose: float = 90.0
    crp_level: float = 1.0          # C-Reactive Protein (inflammation marker)
    homocysteine: float = 10.0

    # Conditions
    diabetes: bool = False
    has_cvd: bool = False
    cvd_onset_age: Optional[int] = None

    # Cumulative tracking
    cumulative_smoking_years: int = 0
    cumulative_obesity_years: int = 0
    cumulative_risk_score: float = 0.0

    # Life history (for debugging/analysis)
    history: List[Dict] = field(default_factory=list)

    def __post_init__(self):
        """Initialize a human with realistic starting characteristics."""
        if not self.gender:
            self._initialize_person()

    def _initialize_person(self):
        """Set up initial characteristics for a new human."""

        # Gender (roughly 50/50)
        self.gender = np.random.choice(["Male", "Female"], p=[0.49, 0.51])

        # Starting age (18-45, weighted toward younger)
        self.age = int(np.random.triangular(18, 25, 45))
        self.start_age = self.age

        # Family history of CVD (~25% have family history)
        self.family_history = np.random.random() < 0.25

        # Genetic risk factor (continuous modifier)
        # Most people are average, some protective, some high risk
        self.genetic_risk_factor = np.random.triangular(0.7, 1.0, 1.8)

        # Initial lifestyle - correlated choices
        self._initialize_lifestyle()

        # Initial clinical measurements - based on age and lifestyle
        self._initialize_clinical()

    def _initialize_lifestyle(self):
        """Set initial lifestyle factors with realistic correlations."""

        # Smoking (~20% smokers, higher in males)
        smoke_prob = 0.22 if self.gender == "Male" else 0.17
        self.smoking = np.random.random() < smoke_prob

        # Exercise (smokers less likely to exercise heavily)
        if self.smoking:
            self.exercise_level = np.random.choice(
                ["Low", "Medium", "High"], p=[0.5, 0.4, 0.1]
            )
        else:
            self.exercise_level = np.random.choice(
                ["Low", "Medium", "High"], p=[0.25, 0.45, 0.30]
            )

        # Diet quality (correlated with exercise)
        if self.exercise_level == "High":
            self.diet_quality = np.random.choice(
                ["Poor", "Medium", "Good"], p=[0.1, 0.3, 0.6]
            )
        elif self.exercise_level == "Low":
            self.diet_quality = np.random.choice(
                ["Poor", "Medium", "Good"], p=[0.4, 0.4, 0.2]
            )
        else:
            self.diet_quality = np.random.choice(
                ["Poor", "Medium", "Good"], p=[0.25, 0.45, 0.30]
            )

        # Alcohol consumption
        self.alcohol = np.random.choice(
            ["None", "Low", "Medium", "High"], p=[0.20, 0.45, 0.25, 0.10]
        )

        # Sleep hours (normal distribution around 7)
        self.sleep_hours = np.clip(np.random.normal(7, 1.2), 4, 10)

        # Stress level
        self.stress_level = np.random.choice(
            ["Low", "Medium", "High"], p=[0.30, 0.45, 0.25]
        )

    def _initialize_clinical(self):
        """Set initial clinical measurements based on age and lifestyle."""

        # BMI - influenced by diet, exercise, age
        base_bmi = 22 if self.diet_quality == "Good" else (26 if self.diet_quality == "Poor" else 24)
        exercise_mod = -2 if self.exercise_level == "High" else (2 if self.exercise_level == "Low" else 0)
        age_mod = (self.age - 25) * 0.05  # Slight increase with age
        self.bmi = np.clip(base_bmi + exercise_mod + age_mod + np.random.normal(0, 2), 18, 45)

        # Blood pressure - influenced by BMI, age, stress, smoking
        base_sbp = 110 + (self.age - 20) * 0.5  # Increases with age
        bmi_effect = (self.bmi - 25) * 1.5
        stress_effect = 5 if self.stress_level == "High" else (-3 if self.stress_level == "Low" else 0)
        smoking_effect = 5 if self.smoking else 0
        self.systolic_bp = np.clip(base_sbp + bmi_effect + stress_effect + smoking_effect + np.random.normal(0, 8), 90, 200)
        self.diastolic_bp = np.clip(self.systolic_bp * 0.65 + np.random.normal(0, 5), 60, 120)

        # Cholesterol - influenced by diet, age, genetics
        base_chol = 170 + (self.age - 20) * 0.8
        diet_effect = -20 if self.diet_quality == "Good" else (20 if self.diet_quality == "Poor" else 0)
        genetic_effect = (self.genetic_risk_factor - 1) * 30
        self.cholesterol = np.clip(base_chol + diet_effect + genetic_effect + np.random.normal(0, 20), 120, 350)

        # Triglycerides - influenced by diet, BMI, alcohol
        base_trig = 100 + (self.bmi - 22) * 5
        alcohol_effect = {"None": -10, "Low": 0, "Medium": 20, "High": 50}[self.alcohol]
        self.triglycerides = np.clip(base_trig + alcohol_effect + np.random.normal(0, 30), 50, 500)

        # Fasting glucose - influenced by BMI, diet, age
        base_glucose = 85 + (self.age - 20) * 0.2 + (self.bmi - 25) * 1
        self.fasting_glucose = np.clip(base_glucose + np.random.normal(0, 8), 70, 200)

        # CRP (inflammation) - influenced by BMI, smoking, stress
        base_crp = 0.5 + (self.bmi - 22) * 0.1
        smoking_crp = 2.0 if self.smoking else 0
        self.crp_level = np.clip(base_crp + smoking_crp + np.random.exponential(0.5), 0.1, 20)

        # Homocysteine - influenced by diet, smoking
        base_homo = 8 + (3 if self.smoking else 0)
        diet_homo = -2 if self.diet_quality == "Good" else (2 if self.diet_quality == "Poor" else 0)
        self.homocysteine = np.clip(base_homo + diet_homo + np.random.normal(0, 2), 5, 25)

        # Diabetes check (based on glucose and BMI)
        diabetes_risk = 0.02 * (1 + (self.fasting_glucose - 100) / 50) * (1 + (self.bmi - 25) / 10)
        self.diabetes = np.random.random() < np.clip(diabetes_risk, 0, 0.15)

    def simulate_year(self) -> bool:
        """
        Simulate one year of life. Returns True if person develops CVD this year.
        """
        if self.has_cvd:
            return False  # Already has CVD

        # Age one year
        self.age += 1
        self.years_simulated += 1

        # Lifestyle changes (people can change habits)
        self._lifestyle_transitions()

        # Update clinical measurements
        self._update_clinical()

        # Track cumulative exposures
        if self.smoking:
            self.cumulative_smoking_years += 1
        if self.bmi >= 30:
            self.cumulative_obesity_years += 1

        # Calculate this year's CVD risk and accumulate
        year_risk = self._calculate_year_risk()
        self.cumulative_risk_score += year_risk

        # Check for CVD event
        # Probability increases with cumulative risk, with a sharp increase after threshold
        cvd_probability = self._calculate_cvd_probability()

        if np.random.random() < cvd_probability:
            self.has_cvd = True
            self.cvd_onset_age = self.age
            return True

        return False

    def _lifestyle_transitions(self):
        """Handle probabilistic lifestyle changes over time."""

        # Smoking transitions
        if self.smoking:
            # Chance to quit (increases slightly with age)
            quit_prob = 0.03 + (self.age - 30) * 0.001
            if np.random.random() < quit_prob:
                self.smoking = False
        else:
            # Chance to start (decreases with age, very low after 40)
            if self.age < 30:
                start_prob = 0.01
            elif self.age < 40:
                start_prob = 0.005
            else:
                start_prob = 0.001
            if np.random.random() < start_prob:
                self.smoking = True

        # Exercise level changes (tends to decrease with age unless effort made)
        if np.random.random() < 0.05:  # 5% chance of change per year
            if self.age > 50 and self.exercise_level != "Low":
                # Older people more likely to reduce exercise
                levels = ["Low", "Medium", "High"]
                current_idx = levels.index(self.exercise_level)
                self.exercise_level = levels[max(0, current_idx - 1)]
            else:
                # Random change
                self.exercise_level = np.random.choice(["Low", "Medium", "High"])

        # Diet changes (can improve or worsen)
        if np.random.random() < 0.03:
            self.diet_quality = np.random.choice(["Poor", "Medium", "Good"])

        # Sleep changes with age (tends to decrease)
        self.sleep_hours = np.clip(
            self.sleep_hours + np.random.normal(-0.02, 0.1),  # Slight decrease over time
            4, 10
        )

        # Alcohol changes
        if np.random.random() < 0.02:
            self.alcohol = np.random.choice(["None", "Low", "Medium", "High"])

    def _update_clinical(self):
        """Update clinical measurements based on current age and lifestyle."""

        # BMI drift (tends to increase with age, modified by lifestyle)
        bmi_change = 0.1  # Base annual increase
        if self.exercise_level == "High":
            bmi_change -= 0.15
        elif self.exercise_level == "Low":
            bmi_change += 0.1
        if self.diet_quality == "Good":
            bmi_change -= 0.1
        elif self.diet_quality == "Poor":
            bmi_change += 0.15
        self.bmi = np.clip(self.bmi + bmi_change + np.random.normal(0, 0.3), 18, 50)

        # Blood pressure (increases with age, BMI, smoking)
        bp_change = 0.5 + (self.bmi - 25) * 0.1
        if self.smoking:
            bp_change += 0.3
        if self.stress_level == "High":
            bp_change += 0.2
        if self.exercise_level == "High":
            bp_change -= 0.3
        self.systolic_bp = np.clip(self.systolic_bp + bp_change + np.random.normal(0, 2), 90, 220)
        self.diastolic_bp = np.clip(self.systolic_bp * 0.65 + np.random.normal(0, 3), 60, 130)

        # Cholesterol (increases with age and poor diet)
        chol_change = 0.5
        if self.diet_quality == "Good":
            chol_change -= 0.5
        elif self.diet_quality == "Poor":
            chol_change += 1.0
        self.cholesterol = np.clip(self.cholesterol + chol_change + np.random.normal(0, 3), 120, 400)

        # Triglycerides
        trig_change = (self.bmi - 25) * 0.5 + {"None": -1, "Low": 0, "Medium": 1, "High": 3}[self.alcohol]
        self.triglycerides = np.clip(self.triglycerides + trig_change + np.random.normal(0, 5), 50, 600)

        # Fasting glucose (increases with age and BMI, diabetes risk)
        glucose_change = 0.3 + (self.bmi - 25) * 0.1
        self.fasting_glucose = np.clip(self.fasting_glucose + glucose_change + np.random.normal(0, 2), 70, 250)

        # Check for diabetes development
        if not self.diabetes:
            diabetes_risk = 0.005 * (1 + (self.fasting_glucose - 100) / 30) * (1 + (self.bmi - 25) / 15)
            diabetes_risk *= (1 + (self.age - 40) / 50) if self.age > 40 else 1
            if np.random.random() < np.clip(diabetes_risk, 0, 0.05):
                self.diabetes = True
                self.fasting_glucose += 20  # Glucose jumps when diabetes develops

        # CRP (inflammation marker)
        base_crp = 0.5 + (self.bmi - 22) * 0.15 + (2.5 if self.smoking else 0)
        self.crp_level = np.clip(base_crp + np.random.exponential(0.3), 0.1, 25)

        # Homocysteine
        base_homo = 8 + (4 if self.smoking else 0) + (self.age - 30) * 0.05
        self.homocysteine = np.clip(base_homo + np.random.normal(0, 1.5), 5, 30)

    def _calculate_year_risk(self) -> float:
        """
        Calculate CVD risk contribution for this year.

        CALIBRATION NOTES:
        - Target: ~15-25% CVD rate in final population
        - Real-world lifetime CVD risk is ~30-50% by age 80
        - Our simulation runs 25-55 years, ending at ages 43-100
        - Risk factors based on Framingham Heart Study coefficients (scaled down)
        """
        risk = 0.0

        # Age risk (exponential increase after 45, but much gentler)
        # Real risk doubles roughly every 10 years after 45
        if self.age > 45:
            risk += ((self.age - 45) / 10) ** 1.3 * 0.15

        # Smoking (current smoking is major risk, cumulative adds modestly)
        # Smokers have ~2x risk, so add moderate per-year contribution
        if self.smoking:
            risk += 0.08
        risk += self.cumulative_smoking_years * 0.003  # Long-term damage

        # BMI/Obesity (risk increases above 30)
        if self.bmi >= 30:
            risk += (self.bmi - 30) * 0.015
        risk += self.cumulative_obesity_years * 0.002

        # Blood pressure (major risk factor above 140)
        if self.systolic_bp > 140:
            risk += (self.systolic_bp - 140) * 0.004
        elif self.systolic_bp > 130:
            risk += (self.systolic_bp - 130) * 0.002

        # Cholesterol (risk above 240, moderate effect)
        if self.cholesterol > 240:
            risk += (self.cholesterol - 240) * 0.002

        # Diabetes (significant risk factor - ~2x risk)
        if self.diabetes:
            risk += 0.15

        # Family history (moderate risk increase)
        if self.family_history:
            risk += 0.05

        # Genetic factor (multiplier)
        risk *= self.genetic_risk_factor

        # Protective factors
        if self.exercise_level == "High":
            risk *= 0.6  # 40% risk reduction
        elif self.exercise_level == "Medium":
            risk *= 0.8  # 20% risk reduction

        if self.diet_quality == "Good":
            risk *= 0.85  # 15% risk reduction

        # Gender (males have ~1.5x higher risk)
        if self.gender == "Male":
            risk *= 1.3

        return max(0, risk)

    def _calculate_cvd_probability(self) -> float:
        """
        Calculate probability of CVD event this year based on cumulative risk.

        CALIBRATION NOTES:
        - Target ~15-25% lifetime CVD rate by end of simulation
        - Real annual CVD incidence is ~1-2% for high-risk individuals
        - Sigmoid threshold calibrated to require substantial risk accumulation
        """

        # Base probability from cumulative risk
        # Sigmoid function - requires cumulative risk score ~8-12 to reach 50% of max probability
        # Higher threshold = fewer CVD cases
        base_prob = 1 / (1 + np.exp(-(self.cumulative_risk_score - 10) / 3))

        # Scale down - even at max, annual probability shouldn't exceed 3%
        base_prob *= 0.03

        # Minimum age for CVD (very rare before 40)
        if self.age < 35:
            base_prob *= 0.02  # Nearly impossible
        elif self.age < 40:
            base_prob *= 0.1   # Very rare
        elif self.age < 45:
            base_prob *= 0.3   # Uncommon
        elif self.age < 50:
            base_prob *= 0.6   # Still reduced

        # Cap at reasonable maximum (3% annual incidence is high)
        return np.clip(base_prob, 0, 0.03)

    def get_snapshot(self) -> Dict:
        """Return current state as a dictionary for DataFrame export."""
        return {
            "Patient ID": self.id,
            "Age": self.age,
            "Gender": self.gender,
            "BMI": round(self.bmi, 1),
            "Blood Pressure": int(self.systolic_bp),  # Systolic only for simplicity
            "Cholesterol Level": int(self.cholesterol),
            "Triglyceride Level": int(self.triglycerides),
            "Fasting Blood Sugar": int(self.fasting_glucose),
            "CRP Level": round(self.crp_level, 3),
            "Homocysteine Level": round(self.homocysteine, 1),
            "Sleep Hours": round(self.sleep_hours, 1),
            "Smoking": "Yes" if self.smoking else "No",
            "Diabetes": "Yes" if self.diabetes else "No",
            "Family History": "Yes" if self.family_history else "No",
            "Exercise Habits": self.exercise_level,
            "Diet": self.diet_quality,
            "Alcohol Consumption": self.alcohol,
            "Stress Level": self.stress_level,
            "Heart Disease Status": "Yes" if self.has_cvd else "No",
            # Additional metadata (can be removed for final dataset)
            "_Years_Simulated": self.years_simulated,
            "_Cumulative_Smoking_Years": self.cumulative_smoking_years,
            "_Cumulative_Risk_Score": round(self.cumulative_risk_score, 2),
            "_CVD_Onset_Age": self.cvd_onset_age
        }


class PopulationSimulator:
    """
    Simulates a population of humans over time to generate realistic CVD data.
    """

    def __init__(self, n_people: int = 10000, seed: int = 42):
        """
        Initialize simulator with n_people humans.

        Args:
            n_people: Number of humans to simulate
            seed: Random seed for reproducibility
        """
        np.random.seed(seed)
        random.seed(seed)

        self.n_people = n_people
        self.population = [Human(id=i) for i in range(n_people)]
        self.simulation_complete = False

        print(f"Initialized population of {n_people} humans")
        print(f"  Age range: {min(h.age for h in self.population)} - {max(h.age for h in self.population)}")
        print(f"  Smokers: {sum(1 for h in self.population if h.smoking)} ({sum(1 for h in self.population if h.smoking)/n_people*100:.1f}%)")
        print(f"  Family history: {sum(1 for h in self.population if h.family_history)} ({sum(1 for h in self.population if h.family_history)/n_people*100:.1f}%)")

    def simulate(self, years_range: tuple = (20, 60), verbose: bool = True) -> pd.DataFrame:
        """
        Simulate each person's life for a random number of years.

        Args:
            years_range: (min_years, max_years) to simulate per person
            verbose: Print progress updates

        Returns:
            DataFrame with final state of all individuals
        """
        min_years, max_years = years_range
        cvd_count = 0

        if verbose:
            print(f"\nSimulating {self.n_people} lives over {min_years}-{max_years} years...")

        for i, human in enumerate(self.population):
            # Determine how many years to simulate for this person
            years_to_simulate = np.random.randint(min_years, max_years + 1)

            # Simulate each year
            for year in range(years_to_simulate):
                developed_cvd = human.simulate_year()
                if developed_cvd:
                    cvd_count += 1
                    break  # Stop simulating after CVD onset (they have CVD now)

            # Progress update
            if verbose and (i + 1) % 1000 == 0:
                print(f"  Simulated {i + 1}/{self.n_people} lives... (CVD cases so far: {cvd_count})")

        self.simulation_complete = True

        if verbose:
            final_cvd = sum(1 for h in self.population if h.has_cvd)
            print(f"\nSimulation complete!")
            print(f"  Total CVD cases: {final_cvd} ({final_cvd/self.n_people*100:.1f}%)")
            print(f"  Final age range: {min(h.age for h in self.population)} - {max(h.age for h in self.population)}")

        return self.get_dataset()

    def get_dataset(self, include_metadata: bool = False) -> pd.DataFrame:
        """
        Export population state as a DataFrame.

        Args:
            include_metadata: Include simulation metadata columns (prefixed with _)

        Returns:
            DataFrame with one row per person
        """
        data = [h.get_snapshot() for h in self.population]
        df = pd.DataFrame(data)

        if not include_metadata:
            # Remove metadata columns
            df = df[[c for c in df.columns if not c.startswith("_")]]

        return df

    def get_statistics(self) -> Dict:
        """Get summary statistics about the simulated population."""
        return {
            "total_population": self.n_people,
            "cvd_cases": sum(1 for h in self.population if h.has_cvd),
            "cvd_rate": sum(1 for h in self.population if h.has_cvd) / self.n_people,
            "smokers": sum(1 for h in self.population if h.smoking),
            "diabetics": sum(1 for h in self.population if h.diabetes),
            "avg_age": np.mean([h.age for h in self.population]),
            "avg_bmi": np.mean([h.bmi for h in self.population]),
            "avg_bp": np.mean([h.systolic_bp for h in self.population]),
            "avg_cholesterol": np.mean([h.cholesterol for h in self.population]),
        }


def generate_realistic_cvd_dataset(
    n_people: int = 10000,
    years_range: tuple = (20, 60),
    output_path: str = None,
    seed: int = 42
) -> pd.DataFrame:
    """
    Main function to generate a realistic CVD dataset.

    Args:
        n_people: Number of patients to simulate
        years_range: (min, max) years to simulate per person
        output_path: If provided, save CSV to this path
        seed: Random seed for reproducibility

    Returns:
        DataFrame with simulated patient data
    """
    # Run simulation
    sim = PopulationSimulator(n_people=n_people, seed=seed)
    df = sim.simulate(years_range=years_range)

    # Print statistics
    stats = sim.get_statistics()
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    print(f"Total patients: {stats['total_population']}")
    print(f"CVD cases: {stats['cvd_cases']} ({stats['cvd_rate']*100:.1f}%)")
    print(f"Current smokers: {stats['smokers']} ({stats['smokers']/stats['total_population']*100:.1f}%)")
    print(f"Diabetics: {stats['diabetics']} ({stats['diabetics']/stats['total_population']*100:.1f}%)")
    print(f"Average age: {stats['avg_age']:.1f}")
    print(f"Average BMI: {stats['avg_bmi']:.1f}")
    print(f"Average BP: {stats['avg_bp']:.0f}")
    print(f"Average Cholesterol: {stats['avg_cholesterol']:.0f}")

    # Save if path provided
    if output_path:
        df.to_csv(output_path, index=False)
        print(f"\nDataset saved to: {output_path}")

    return df


# =============================================================================
# MAIN - Run if executed directly
# =============================================================================

if __name__ == "__main__":
    # Generate dataset matching our original format
    df = generate_realistic_cvd_dataset(
        n_people=10000,
        years_range=(25, 55),
        output_path="../data/heart_disease_simulated.csv",
        seed=42
    )

    print("\n" + "="*60)
    print("SAMPLE DATA")
    print("="*60)
    print(df.head(10).to_string())

    print("\n" + "="*60)
    print("COLUMN SUMMARY")
    print("="*60)
    print(df.describe())
