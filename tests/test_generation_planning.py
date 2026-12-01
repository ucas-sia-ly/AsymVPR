"""CPU integration checks for source-grounded planning and saved VLM responses."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from generation import planning


def evidence(*present, uncertain=()):
    return dict(scene_summary='Existing paved street beside a parked blue vehicle', features={
        name: dict(status='present' if name in present else 'uncertain' if name in uncertain else 'absent',
                   evidence='Visible source evidence' if name in present else 'No confirmed visible evidence')
        for name in planning.POLICY['features']})


def composition(style='sodium_lamps', origins=('off_frame',), surface='dry'):
    return dict(variants=[dict(
        style_id=style, style_name='Warm directional street illumination', weather='night',
        surface_state=surface, lighting='Warm local ground illumination', exposure='Natural night exposure',
        illumination=[dict(origin=origin, evidence='Outside the left crop', surfaces='Existing road and curb',
                           direction='From upper left', falloff='Fading across the far side')
                      for origin in origins],
        appearance_prompt='Relight this exact paved street as a natural late night photograph. '
            'Warm directional light from outside the left edge illuminates the existing curb and nearby road, '
            'fading across the far side into weak ambient darkness. Keep material colours varied and useful '
            'permanent details readable with restrained highlights and modest photographic noise.')])


class PlanningTests(unittest.TestCase):
    def test_vehicle_glazing_does_not_support_building_or_shop_window_light(self):
        source = evidence('outdoors', 'vehicle_windows', 'visible_vehicles', 'drivable_road',
                          'ordinary_glass_doors', 'billboards')
        eligible, _ = planning.eligible_styles(source)
        self.assertNotIn('residential_windows', eligible)
        self.assertNotIn('shopfronts', eligible)
        self.assertNotIn('headlights', eligible)
        source['features']['residential_windows']['status'] = 'present'
        with self.assertRaisesRegex(ValueError, 'building_windows'):
            planning.source_evidence(source)

    def test_uncertain_evidence_cannot_authorize_a_required_object(self):
        source = evidence('outdoors', 'building_entrances', uncertain=('covered_passage',))
        self.assertNotIn('covered_fluorescent', planning.eligible_styles(source)[0])
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            planning.compose_request(source, 'covered_fluorescent')
        source['features']['covered_passage']['status'] = 'present'
        self.assertIn('covered_fluorescent', planning.eligible_styles(source)[0])

    def test_coverage_allocation_excludes_unsupported_and_retired_styles(self):
        source = evidence('outdoors', 'drivable_road')
        eligible, _ = planning.eligible_styles(source)
        coverage = {name: dict(saved=100, mismatch=0, pending=0) for name in eligible}
        coverage['sodium_lamps']['saved'] = 0
        self.assertEqual(planning.select_style(source, coverage), 'sodium_lamps')
        self.assertEqual(len(planning.STYLES), 29)
        self.assertNotIn('mercury_vapor', planning.STYLES)
        first = planning.select_style(source, source_key='exact_source_1')
        self.assertEqual(first, planning.select_style(source, source_key='exact_source_1'))
        coverage['sodium_lamps']['pending'] = 101
        self.assertNotEqual(planning.select_style(source, coverage), 'sodium_lamps')

    def test_off_frame_light_keeps_emitter_outside_source_and_retains_vlm_prose(self):
        source = evidence('outdoors', 'drivable_road')
        response = composition()
        prompt = planning.render_prompt(response, source, 'sodium_lamps')
        self.assertTrue(prompt.startswith(response['variants'][0]['appearance_prompt']))
        self.assertIn('OUTSIDE THE FRAME; do not insert an in-frame emitter', prompt)
        self.assertIn('MUST PRESERVE', prompt)
        self.assertIn('Declared ground surface state: dry.', prompt)
        response['variants'][0]['illumination'][0]['origin'] = 'visible_fixture'
        with self.assertRaisesRegex(ValueError, 'Unsupported light origin'):
            planning.render_prompt(response, source, 'sodium_lamps')

    def test_mixed_lighting_requires_both_window_and_street_origins(self):
        source = evidence('outdoors', 'drivable_road', 'building_windows')
        with self.assertRaisesRegex(ValueError, 'required illumination'):
            planning.render_prompt(composition('mixed_window_street', ('existing_opening',)),
                                   source, 'mixed_window_street')
        planning.render_prompt(composition('mixed_window_street', ('existing_opening', 'off_frame')),
                               source, 'mixed_window_street')

    def test_wet_mechanism_requires_compatible_ground_and_assigned_style(self):
        source = evidence('outdoors', 'paved_ground')
        with self.assertRaisesRegex(ValueError, 'Ground surface'):
            planning.render_prompt(composition('wet_reflections'), source, 'wet_reflections')
        planning.render_prompt(composition('wet_reflections', surface='wet'), source, 'wet_reflections')
        with self.assertRaisesRegex(ValueError, 'changed the assigned style'):
            planning.render_prompt(composition('damp_matte', surface='wet'), source, 'wet_reflections')

    def test_cpu_cli_links_exact_image_to_requests_and_renders_saved_responses(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / 'source.jpg'
            Image.new('RGB', (8, 6), 'gray').save(image)
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                planning.main(['analyze', str(image)])
            analysis = json.loads(buffer.getvalue())
            self.assertEqual(analysis['source']['sha256'], planning.sha256(image))
            self.assertEqual(analysis['source']['dimensions'], [8, 6])
            analysis_path = root / 'analysis.json'
            analysis_path.write_text(buffer.getvalue())
            source = root / 'evidence.json'
            source.write_text(json.dumps(evidence('outdoors', 'drivable_road')))
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                planning.main(['compose', str(analysis_path), str(source), '--style', 'sodium_lamps'])
            request = root / 'request.json'
            request.write_text(buffer.getvalue())
            response = root / 'response.json'
            response.write_text('```json\n' + json.dumps(composition()) + '\n```')
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                planning.main(['render', str(request), str(response)])
            rendered = json.loads(buffer.getvalue())
            self.assertFalse(rendered['eligible_for_training'])
            self.assertEqual(rendered['quality_audit_status'], 'not_run')
            self.assertIn('Keep material colours varied', rendered['prompt'])
            self.assertEqual(rendered['source'], analysis['source'])
            Image.new('RGB', (8, 6), 'red').save(image)
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                planning.main(['render', str(request), str(response)])


if __name__ == '__main__':
    unittest.main()
