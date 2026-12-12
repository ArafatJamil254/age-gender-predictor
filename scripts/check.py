"""Quick checks: weights load, sample predictions look sane.

Run from the project root:
    python scripts/check.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from PIL import Image

from model.predict import predict

SAMPLES = [
    ('sample1.jpg', 8, 'Female'),
    ('sample2.jpg', 25, 'Male'),
    ('sample3.jpg', 45, 'Female'),
    ('sample4.jpg', 70, 'Male'),
]


def main():
    for filename, true_age, true_gender in SAMPLES:
        image = Image.open(os.path.join('samples', filename))
        result = predict(image)

        assert 0 <= result['age'] <= 100, result
        total = result['male_prob'] + result['female_prob']
        assert abs(total - 1.0) < 0.001, result

        print(f"{filename}: true {true_gender} {true_age} years -> "
              f"predicted {result['gender']} "
              f"about {round(result['age'])} years "
              f"(male {result['male_prob'] * 100:.1f}%, "
              f"female {result['female_prob'] * 100:.1f}%)")

    print('All checks passed.')


if __name__ == '__main__':
    main()
