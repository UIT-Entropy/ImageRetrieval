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
        self.assertIn('sọc áo len', phrases('Người mặc áo len sọc ngang quay lưng.'))

    def test_separates_people_and_scene_but_keeps_pronouns(self):
        query = SearchRequest(text=(
            'Một người đàn ông rửa tay. Anh ấy mặc áo sơ mi xanh. '
            'Một chiếc khăn màu cam vắt trên vòi. '
            'Ở phòng khách, một người mặc áo trắng ngồi trên sofa. '
            'Phía sau người đàn ông có một người phụ nữ đứng gần bếp nấu. '
            'Lúc đó là buổi trưa.'
        ))
        self.assertEqual(len(query.caption_parts), 4)
        self.assertIn('Anh ấy mặc áo sơ mi xanh', query.caption_parts[0])
        self.assertTrue(query.caption_parts[1].startswith('Một chiếc khăn'))
        self.assertEqual(query.scene_hour_range, (11, 13))
        self.assertNotIn('buổi trưa', query.combined_text)
        self.assertIsNone(query.model_copy(update={'hour_from': 9}).scene_hour_range)

    def test_qa_keeps_scene_and_removes_unknown_count(self):
        query = SearchRequest(text=(
            'Một người mặc áo xanh cầm thớt. Một người mặc áo len quay lưng. '
            'Hỏi tại thời điểm đó có tổng cộng bao nhiêu người trong khung hình?'
        ))
        self.assertEqual(len(query.caption_parts), 2)
        self.assertNotIn('bao nhiêu', query.combined_text)
        self.assertFalse(query.single_kitchen_person)
        self.assertFalse(query.objects)

    def test_scene_matches_across_blocks_and_kitchen_count_is_soft(self):
        rows = [
            {'imageID': 'one', 'caption': 'Trong bếp, người tóc dài cầm điện thoại. Trong phòng khách, người mặc áo xám ngồi. Trên đảo có khay.'},
            {'imageID': 'two', 'caption': 'Trong bếp, người tóc dài cầm điện thoại. Trong bếp, người mặc áo xám đứng. Trên đảo có khay.'},
        ]
        query = SearchRequest(text=(
            'Một người tóc dài cầm điện thoại. Không có ai khác trong bếp. Trên đảo có khay.'
        ))
        evidence = CaptionEvidence(rows)
        self.assertEqual(len(query.caption_parts), 2)
        self.assertEqual(evidence.kitchen_people, {'one': 1, 'two': 2})
        self.assertNotIn('Không có ai khác', query.combined_text)
        scores = evidence.coverage(query.caption_parts, ['one', 'two'], single_kitchen=query.single_kitchen_person)
        self.assertGreater(scores['one'], scores['two'])
        self.assertGreater(scores['two'], 0)

    def test_position_stays_with_the_person_wearing_and_doing_it(self):
        query = ['Người áo xanh cầm dao cạnh tủ lạnh.']
        rows = [
            {'imageID': 'match', 'caption': 'Ở khu tủ lạnh, người mặc áo xanh cầm dao. Trước bếp nấu, người mặc áo trắng đứng.'},
            {'imageID': 'swap', 'caption': 'Trước bếp nấu, người mặc áo xanh cầm dao. Ở khu tủ lạnh, người mặc áo trắng đứng.'},
        ]
        scores = CaptionEvidence(rows).coverage(query, ['match', 'swap'])
        self.assertGreater(scores['match'], scores['swap'])
        self.assertIn('vị trí:bếp nấu', phrases('Ngay trước nửa trái của bếp nấu'))
        self.assertNotIn('vị trí:tủ lạnh', phrases('Người này nhìn về phía tủ lạnh'))
