import math
import unittest

from htp.constraints import check_path
from htp.geometry import FieldParams, PathPoint, VehicleParams


class ConstraintTests(unittest.TestCase):
    def test_front_wheels_are_checked_before_rear_axle_enters_crop(self):
        vp = VehicleParams(
            wheelbase_m=3.0,
            track_width_m=2.0,
            max_steer_deg=35.0,
            max_speed_ms=0.5,
            max_reverse_speed_ms=0.5,
        )
        fp = FieldParams(
            headland_depth_m=10.0,
            row_spacing_m=2.0,
            furrow_half_width_m=0.30,
            n_rows=8,
        )

        # Rear axle centre is still above y=0, but front wheels are already
        # in the crop zone and shifted between furrow lanes.
        pt = PathPoint(x=3.5, y=0.5, theta=-math.pi / 2, s=0.0, v=1.0)

        violations = check_path([pt], vp, fp)

        self.assertEqual(violations["headland"], [])
        self.assertEqual(violations["furrow"], [0])


if __name__ == "__main__":
    unittest.main()
