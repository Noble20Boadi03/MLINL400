import csv
import math
import os
import random


def clip(x, lo, hi):
    return min(hi, max(lo, x))


def main(out_path: str = "students.csv", n: int = 1000, seed: int = 42) -> None:
    random.seed(seed)

    with open(out_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["age", "gender", "height", "weight", "hours of learning", "exam score"])

        for _ in range(n):
            gender = random.choice(["male", "female"])

            # Age: mostly 18-25
            age = int(round(random.gauss(21, 2)))
            age = int(clip(age, 18, 25))

            # Height (cm): depends on gender
            if gender == "male":
                height_cm = random.gauss(175, 7)
            else:
                height_cm = random.gauss(162, 6)
            height_cm = clip(height_cm, 140, 200)

            # Weight (kg): derived from BMI and height
            bmi = clip(random.gauss(23, 3), 16, 35)
            height_m = height_cm / 100.0
            weight_kg = bmi * (height_m ** 2)

            # Study hours per day (0-12), skewed toward ~5
            hours = random.triangular(0, 12, 5)

            # Exam score correlated with hours and slightly with age
            score = 50 + 5 * hours + random.gauss(0, 10) + (age - 21) * 0.5
            score = clip(score, 0, 100)

            writer.writerow([
                age,
                gender,
                round(height_cm, 1),
                round(weight_kg, 1),
                round(hours, 1),
                int(round(score)),
            ])


if __name__ == "__main__":
    main()

