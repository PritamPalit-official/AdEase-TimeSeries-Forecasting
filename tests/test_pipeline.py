import unittest
import datetime

def calculate_conversion_rate(clicks, impressions):
    """Reflected logic: Calculates click-through rate or conversion rate."""
    if not impressions or impressions <= 0:
        return 0.0
    return round((clicks / impressions) * 100, 2)

def extract_time_features(date_str):
    """Reflected logic: Extracts year, month, day, and weekday from string."""
    try:
        dt = datetime.datetime.strptime(date_str, "%Y-%m-%d")
        return dt.year, dt.month, dt.day, dt.weekday()
    except ValueError:
        return None

class TestAdEasePipeline(unittest.TestCase):
    def test_conversion_rate(self):
        self.assertEqual(calculate_conversion_rate(50, 1000), 5.0)
        self.assertEqual(calculate_conversion_rate(0, 1000), 0.0)
        self.assertEqual(calculate_conversion_rate(50, 0), 0.0)
        
    def test_time_features(self):
        feat = extract_time_features("2026-07-02")
        self.assertIsNotNone(feat)
        self.assertEqual(feat[0], 2026)
        self.assertEqual(feat[1], 7)
        self.assertEqual(feat[2], 2)
        self.assertEqual(feat[3], 3) # Thursday is 3
        
        self.assertIsNone(extract_time_features("invalid-date"))

if __name__ == '__main__':
    unittest.main()
