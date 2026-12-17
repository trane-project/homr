import os
import tempfile
import unittest

import cv2
import numpy as np

from homr.bounding_boxes import RotatedBoundingBox
from homr.debug import Debug
from homr.model import MultiStaff, Staff, StaffPoint
from homr.staff_detection import (
    RawStaff,
    StaffAnchor,
    StaffLineSegment,
    connect_staff_lines,
    detect_staff,
    estimate_unit_size_from_clefs,
    filter_neighbor_page,
    find_horizontal_lines,
    merge_staffs_in_same_row,
)
from homr.staff_position_save_load import load_staff_positions, save_staff_positions


def makeBoundingBox(x: float, y: float) -> RotatedBoundingBox:
    w, h = 40.0, 2.0
    angle = 0.0
    return RotatedBoundingBox(((x, y), (w, h), angle), np.array([]))


def make_box(
    center_x: float, center_y: float, width: float, height: float, angle: float = 0.0
) -> RotatedBoundingBox:
    box = ((center_x, center_y), (width, height), angle)
    contour = cv2.boxPoints(box).astype(np.int32).reshape(-1, 1, 2)
    return RotatedBoundingBox(box, contour)


def make_staff(min_x: float, max_x: float, top: float) -> Staff:
    y = [top + 10 * i for i in range(5)]
    return Staff([StaffPoint(min_x, y, 0), StaffPoint(max_x, y, 0)])


def make_raw_staff(min_x: float, max_x: float, top: float) -> RawStaff:
    """A staff with a unit size of 10 and one fragment per line."""
    lines = []
    for i in range(5):
        box = ((float(min_x + max_x) / 2, top + 10 * i), (float(max_x - min_x), 2.0), 0.0)
        contour = cv2.boxPoints(box).astype(np.int32).reshape(-1, 1, 2)
        lines.append(StaffLineSegment(i, [RotatedBoundingBox(box, contour)]))
    clef = RotatedBoundingBox(((min_x + 10, top + 20), (20, 40), 0), np.array([]))
    return RawStaff(0, lines, [StaffAnchor(lines, clef)])


class TestStaffDetection(unittest.TestCase):
    def test_merge_staffs_in_same_row(self) -> None:
        left = make_raw_staff(100, 500, 100)
        after_clef_change = make_raw_staff(600, 1500, 100)
        next_row = make_raw_staff(100, 500, 300)
        shifted_by_a_line = make_raw_staff(600, 1500, 310)
        neighbor_page = make_raw_staff(1800, 2500, 100)

        # The clef covers the gap of the first row, the second row has an empty gap
        ink = np.zeros((400, 2600), dtype=np.uint8)
        ink[100:141, 490:610] = 1

        result = merge_staffs_in_same_row(
            [left, after_clef_change, next_row, shifted_by_a_line, neighbor_page], ink
        )

        self.assertEqual(4, len(result))
        merged = next(staff for staff in result if staff.min_y < 200 and staff.max_x < 1600)
        self.assertAlmostEqual(100, merged.min_x, delta=2)
        self.assertAlmostEqual(1500, merged.max_x, delta=2)

    def test_merge_staffs_in_same_row_not_across_gutter(self) -> None:
        left_page = make_raw_staff(100, 500, 100)
        right_page = make_raw_staff(600, 1500, 100)
        ink = np.zeros((200, 1600), dtype=np.uint8)
        ink[100:141, 100:501] = 1
        ink[100:141, 600:1501] = 1

        result = merge_staffs_in_same_row([left_page, right_page], ink)

        self.assertEqual(2, len(result))

    def test_filter_neighbor_page(self) -> None:
        page = [make_staff(500, 1500, top) for top in (100, 300, 500)]
        indented = make_staff(700, 1500, 700)
        neighbor_page = make_staff(100, 350, 300)

        result = filter_neighbor_page([*page, indented, neighbor_page])

        self.assertEqual([*page, indented], result)

    def test_filter_neighbor_page_keeps_left_of_two_pages(self) -> None:
        left_page = [make_staff(100, 900, top) for top in (100, 300, 500)]
        right_page = [make_staff(1000, 1800, top) for top in (150, 350, 550)]

        result = filter_neighbor_page(left_page + right_page)

        self.assertEqual(left_page, result)

    def test_connect_staff_lines(self) -> None:
        lines = [makeBoundingBox(100, 100), makeBoundingBox(50, 100), makeBoundingBox(150, 100)]
        result = connect_staff_lines(lines, 5)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].staff_fragments, [lines[1], lines[0], lines[2]])

    def test_find_horizontal_lines_without_lines(self) -> None:
        empty = np.zeros((200, 20), dtype=np.uint8)
        self.assertEqual([], find_horizontal_lines(empty, 10))

    def test_estimate_unit_size_from_clefs(self) -> None:
        lines = [
            RotatedBoundingBox(((300, 100 + 10 * i), (400, 2), 0), np.array([])) for i in range(5)
        ]
        clef = RotatedBoundingBox(((150, 120), (20, 40), 0), np.array([]))

        self.assertAlmostEqual(10, estimate_unit_size_from_clefs(lines, [clef]) or 0, delta=0.5)
        self.assertIsNone(estimate_unit_size_from_clefs(lines, []))


def make_rhythm_lines() -> tuple[list[RotatedBoundingBox], list[RotatedBoundingBox], np.ndarray]:
    positions = ((150, 100), (280, 100), (410, 100), (540, 100), (670, 100), (760, 80))
    fragments = [make_box(center_x, 150, width, 4) for center_x, width in positions]
    bars = [make_box(300, 150, 5, 50), make_box(725, 150, 5, 50)]
    image = np.zeros((300, 900), dtype=np.uint8)
    image[148:152, 100:801] = 1
    return fragments, bars, image


class TestRhythmStaffDetection(unittest.TestCase):
    def test_detect_staff_finds_rhythm_staff(self) -> None:
        fragments, bars, image = make_rhythm_lines()
        debug = Debug(np.zeros((300, 900, 3), dtype=np.uint8), "test.png", False)

        staffs = detect_staff(debug, image, fragments, [], bars)
        self.assertEqual(1, len(staffs))
        self.assertTrue(staffs[0].is_rhythm_staff)
        self.assertLess(staffs[0].min_y, 150)
        self.assertGreater(staffs[0].max_y, 150)

    def test_detect_staff_ignores_five_line_staff_with_bar_lines(self) -> None:
        ys = (100, 120, 140, 160, 180)
        fragments = [make_box(450, y, 700, 4) for y in ys]
        bars = [make_box(300, 140, 5, 90), make_box(700, 140, 5, 90)]
        image = np.zeros((300, 900), dtype=np.uint8)
        for y in ys:
            image[y - 1 : y + 2, 100:801] = 1
        debug = Debug(np.zeros((300, 900, 3), dtype=np.uint8), "test.png", False)

        staffs = detect_staff(debug, image, fragments, [], bars)
        self.assertFalse(any(staff.is_rhythm_staff for staff in staffs))

    def test_single_bare_horizontal_line_is_detected_but_dropped_later(self) -> None:
        # Detection accepts a single rhythm line without notes; the output stage drops empty rhythm
        # staves so this does not become a part or instrument.
        fragments = [make_box(450, 150, 700, 4)]
        bars = [make_box(300, 150, 5, 50), make_box(650, 150, 5, 50)]
        image = np.zeros((300, 900), dtype=np.uint8)
        image[148:152, 100:801] = 1
        debug = Debug(np.zeros((300, 900, 3), dtype=np.uint8), "test.png", False)

        staffs = detect_staff(debug, image, fragments, [], bars)
        self.assertEqual(1, len(staffs))
        self.assertTrue(staffs[0].is_rhythm_staff)

    def test_rhythm_staff_sidecar_round_trip(self) -> None:
        image = np.zeros((300, 900, 3), dtype=np.uint8)
        staff = make_staff(100, 500, 100)
        staff.is_rhythm_staff = True
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "staffs.txt")
            save_staff_positions([MultiStaff([staff], [])], (300, 900), path)
            loaded = load_staff_positions(Debug(image, "test.png", False), image, path, 0)

        self.assertEqual(1, len(loaded))
        self.assertTrue(loaded[0].staffs[0].is_rhythm_staff)

    def test_detect_staff_finds_rhythm_staff_next_to_normal_staff(self) -> None:
        # Normal five-line staff on the left, sharing the row with a rhythm staff on the right.
        normal_ys = (100, 120, 140, 160, 180)
        normal_fragments = [make_box(350, y, 500, 4) for y in normal_ys]
        rhythm_positions = ((810, 100), (950, 100), (1090, 100), (1210, 80))
        rhythm_fragments = [make_box(x, 140, width, 4) for x, width in rhythm_positions]
        bars = [make_box(300, 140, 5, 90), make_box(1000, 140, 5, 50)]
        image = np.zeros((300, 1400), dtype=np.uint8)
        for y in normal_ys:
            image[y - 1 : y + 3, 100:601] = 1
        image[138:142, 760:1251] = 1
        debug = Debug(np.zeros((300, 1400, 3), dtype=np.uint8), "test.png", False)

        staffs = detect_staff(debug, image, normal_fragments + rhythm_fragments, [], bars)
        rhythm_staffs = [staff for staff in staffs if staff.is_rhythm_staff]
        normal_staffs = [staff for staff in staffs if not staff.is_rhythm_staff]
        self.assertEqual(1, len(rhythm_staffs))
        self.assertEqual(1, len(normal_staffs))
