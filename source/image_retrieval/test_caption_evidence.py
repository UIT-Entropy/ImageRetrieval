import unittest

from caption_index import CaptionEvidence, phrases
from search_api import SearchRequest


class CaptionEvidenceTest(unittest.TestCase):
    def test_attaches_action_to_person_and_keeps_followup(self):
        rows = [
            {'imageID': 'match', 'caption': 'Người mặc sơ mi xám rửa tay. Người mặc áo xanh đứng nhìn. Người này đeo camera trên đầu và cầm chiếc thớt cam.'},
            {'imageID': 'swapped', 'caption': 'Người mặc áo xanh rửa tay. Người mặc sơ mi xám đứng nhìn. Người này đeo camera trên đầu và cầm chiếc thớt cam.'},
        ]
        scores = CaptionEvidence(rows).coverage(
            ['người sơ mi xám rửa tay', 'người áo xanh đeo camera trên đầu cầm thớt cam'],
            ['match', 'swapped'])
        self.assertGreater(scores['match'], scores['swapped'])

    def test_splits_location_prefixed_subject_but_keeps_followup(self):
        query = SearchRequest(text='Người áo đen ở đảo bếp. Người này đứng cúi. Ở đầu đảo, người áo sọc quay lưng.')
        self.assertEqual(query.caption_parts, [
            'Người áo đen ở đảo bếp. Người này đứng cúi',
            'Ở đầu đảo, người áo sọc quay lưng.',
        ])

    def test_striped_shirt_matches_across_intervening_details(self):
        feature = 'sọc áo len nâu trắng'
        self.assertIn(feature, phrases('Áo len sọc nâu trắng'))
        self.assertIn(feature, phrases('Áo len dài tay vai màu kem, sọc trắng và nâu ngang ngực'))
