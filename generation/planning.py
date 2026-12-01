"""Prepare scene-conditioned VLM requests and render their saved responses on CPU.

Adapted from WORKSPACE's late typed-evidence policy; see PROVENANCE.json.
This compact planning interface does not reproduce historical orchestration or
claim that every frozen image used these later rules. It never loads a model.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from .freeze import sha256

ROOT = Path(__file__).resolve().parent
POLICY = json.loads((ROOT / 'planning_policy.json').read_text())
CATALOG = json.loads((ROOT / 'styles.json').read_text())
STYLES = {style['id']: style for style in CATALOG['styles']}
ANALYSIS_SYSTEM = (
    'Inspect the original photograph for visual place recognition. Describe only '
    'visible evidence. Do not infer objects because they would help a night edit. '
    'Distinguish building windows from vehicle windows, shop display glazing '
    'from glass doors, and roofed passages from ordinary entrances.')


def read_json(path):
    """Read saved JSON, including a VLM response enclosed in a Markdown fence."""
    text = Path(path).read_text().strip()
    if text.startswith('```') and text.endswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object')
    return value


def require_text(value, name, minimum=1, maximum=None):
    if not isinstance(value, str) or len(value.strip().split()) < minimum:
        raise ValueError(f'Missing or too short {name}')
    if maximum is not None and len(value.split()) > maximum:
        raise ValueError(f'Too long {name}; maximum {maximum} words')
    if re.search(r'\b(?:REPLACE|CHOOSE|placeholder)\b', value, re.I):
        raise ValueError(f'Unreplaced placeholder in {name}')
    return value.strip()


def source_evidence(value):
    """Validate typed visible evidence, without treating it as verified truth."""
    if not isinstance(value, dict):
        raise ValueError('Source evidence must be an object')
    require_text(value.get('scene_summary'), 'scene_summary', 3)
    features = value.get('features')
    if not isinstance(features, dict) or set(features) != set(POLICY['features']):
        raise ValueError('Every source feature requires explicit typed evidence')
    for name, item in features.items():
        if not isinstance(item, dict) or item.get('status') not in ('present', 'absent', 'uncertain'):
            raise ValueError(f'Invalid source feature {name}')
        require_text(item.get('evidence'), f'{name} evidence', 2)
    for feature, prerequisite in (
        ('residential_windows', 'building_windows'),
        ('shopfront_display_windows', 'building_windows'),
        ('visible_headlight_faces', 'visible_vehicles'),
        ('visible_taillight_faces', 'visible_vehicles'),
    ):
        if features[feature]['status'] == 'present' and features[prerequisite]['status'] != 'present':
            raise ValueError(f'{feature} requires positively visible {prerequisite}')
    return value


def eligible_styles(evidence):
    """A style's requirement groups are AND clauses containing OR alternatives."""
    source_evidence(evidence)
    present = {name for name, item in evidence['features'].items() if item['status'] == 'present'}
    eligible, excluded = [], {}
    for name, style in STYLES.items():
        missing = [group for group in [['outdoors'], *style['requires']] if not present.intersection(group)]
        if missing:
            excluded[name] = missing
        else:
            eligible.append(name)
    return eligible, excluded


def select_style(evidence, coverage=None, *, seed=42, source_key=''):
    """Choose a supported, underrepresented style with deterministic tie breaks.

    Coverage records contain saved, mismatch and pending counts. A caller can
    reserve each choice by incrementing pending before planning another image.
    """
    eligible, _ = eligible_styles(evidence)
    if not eligible:
        raise ValueError('No supported night style; never invent its prerequisites')
    coverage = coverage or {}

    def priority(name):
        counts = coverage.get(name, {})
        for field in ('saved', 'mismatch', 'pending'):
            if type(counts.get(field, 0)) is not int or counts.get(field, 0) < 0:
                raise ValueError('Coverage counts must be nonnegative integers')
        saved, mismatch, pending = (counts.get(field, 0) for field in ('saved', 'mismatch', 'pending'))
        if mismatch > saved:
            raise ValueError('Mismatches exceed saved images')
        identity = json.dumps([POLICY['version'], seed, source_key, name], ensure_ascii=False,
                              sort_keys=True, allow_nan=False, separators=(',', ':'))
        return saved - mismatch + pending, hashlib.sha256(identity.encode()).hexdigest()

    return min(eligible, key=priority)


def supported_origins(evidence, style):
    present = {name for name, item in evidence['features'].items() if item['status'] == 'present'}
    origins = {'off_frame', 'ambient'}
    for feature, origin in (
        ('visible_fixed_luminaires', 'visible_fixture'),
        ('building_windows', 'existing_opening'),
        ('existing_signs', 'existing_sign'),
        ('visible_vehicles', 'existing_vehicle'),
    ):
        if feature in present:
            origins.add(origin)
    if {'drivable_road', 'safe_vehicle_space'} <= present:
        origins.add('introduced_vehicle')
    return origins.intersection(style['allowed_origins'])


def image_identity(image):
    from PIL import Image

    path = Path(image).resolve()
    with Image.open(path) as opened:
        dimensions = list(opened.size)
    return dict(path=str(path), sha256=sha256(path), dimensions=dimensions)


def analysis_request(image):
    """Bind an analysis request to the exact source image, not just a place ID."""
    shape = dict(scene_summary='specific visible scene', features={
        name: dict(status='present|absent|uncertain', evidence='actual visible evidence')
        for name in POLICY['features']})
    return dict(
        phase='analysis', policy_version=POLICY['version'], system=ANALYSIS_SYSTEM,
        source=image_identity(image),
        request=('Inspect the attached ORIGINAL image. Return JSON only. For every feature choose '
                 'present, absent or uncertain and give concise visible evidence; never manufacture '
                 'support for a future light. Return every field in this shape: ' + json.dumps(shape) +
                 '\nFeature definitions: ' + json.dumps(POLICY['features'])),
    )


def compose_request(evidence, style):
    if style not in eligible_styles(evidence)[0]:
        raise ValueError('Unsupported or retired night style')
    mechanism = STYLES[style]
    origins = supported_origins(evidence, mechanism)
    groups = [sorted(origins.intersection(group)) for group in mechanism['required_origin_groups']]
    if not origins or any(not group for group in groups):
        raise ValueError('No source-supported light origin satisfies the mechanism')
    shape = dict(variants=[dict(
        style_id=style, style_name='REPLACE with original descriptive name', weather='night',
        surface_state='dry|wet|mixed', lighting='REPLACE with source-specific light distribution',
        exposure='REPLACE with night camera response', illumination=[dict(
            origin='CHOOSE one supported origin', evidence='REPLACE with source anchor or off-frame location',
            surfaces='REPLACE with existing receiving surfaces', direction='REPLACE with light incidence direction',
            falloff='REPLACE with spatial light decay')],
        appearance_prompt='REPLACE with 40-200 words of image-specific English prose')])
    return dict(
        phase='compose', policy_version=POLICY['version'], style_id=style,
        source_evidence=evidence, system=POLICY['system'],
        request=('Write exactly one image-specific English NIGHT variant for the attached original image. '
                 'Preserve viewpoint, permanent structures, signs and fixed fixtures. Use 40-200 words '
                 'for appearance_prompt. A black sky over daylight surfaces is insufficient. '
                 'Do not copy response-shape descriptions as prose. Return JSON only: ' + json.dumps(shape) +
                 '\nVisible source evidence: ' + json.dumps(evidence) +
                 '\nAssigned mechanism, not a prompt template: ' + json.dumps(mechanism) +
                 '\nAllowed source-supported origins: ' + json.dumps(sorted(origins)) +
                 '\nInclude at least one origin from EACH requirement group: ' + json.dumps(groups) +
                 '\nKeep off-frame emitters outside the image. Vehicle glazing is not building '
                 'window light. Declare dry/wet/mixed ground consistently. ' +
                 'MUST PRESERVE: ' + POLICY['preserve'] + '\nMAY CHANGE: ' + POLICY['allow']),
    )


def validate_variant(response, evidence, style):
    """Check metadata and source permissions; this does not audit image quality."""
    if style not in eligible_styles(evidence)[0]:
        raise ValueError('Unsupported or retired night style')
    entries = response.get('variants')
    if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], dict):
        raise ValueError('Exactly one night variant required')
    entry = entries[0]
    if entry.get('style_id') != style or entry.get('weather') != 'night':
        raise ValueError('Composer changed the assigned style or night condition')
    for field, minimum in (('style_name', 2), ('lighting', 3), ('exposure', 2)):
        require_text(entry.get(field), field, minimum)
    require_text(entry.get('appearance_prompt'), 'appearance_prompt', 40, 200)
    mechanism = STYLES[style]
    surface = entry.get('surface_state')
    if surface not in mechanism.get('required_surface_states', ('dry', 'wet', 'mixed')):
        raise ValueError('Ground surface conflicts with the selected mechanism')
    illumination = entry.get('illumination')
    if not isinstance(illumination, list) or not 1 <= len(illumination) <= 3:
        raise ValueError('One to three illumination entries required')
    allowed, origins = supported_origins(evidence, mechanism), set()
    for light in illumination:
        if not isinstance(light, dict) or light.get('origin') not in allowed:
            raise ValueError('Unsupported light origin; do not invent a source object')
        for field in ('evidence', 'surfaces', 'direction', 'falloff'):
            require_text(light.get(field), f'illumination {field}', 2)
        origins.add(light['origin'])
    if any(not origins.intersection(group) for group in mechanism['required_origin_groups']):
        raise ValueError('Missing a required illumination origin')
    return entry


def render_prompt(response, evidence, style):
    entry = validate_variant(response, evidence, style)
    lights = []
    for light in entry['illumination']:
        origin = ('OUTSIDE THE FRAME; do not insert an in-frame emitter'
                  if light['origin'] == 'off_frame' else light['origin'])
        lights.append(origin + ': ' + light['evidence'] + '. Illuminate ' + light['surfaces'] +
                      '; direction: ' + light['direction'] + '; falloff: ' + light['falloff'] + '.')
    return (entry['appearance_prompt'].strip() + '\n\nLIGHTING SOURCE CONTRACT\n' + '\n'.join(lights) +
            '\n\nMUST PRESERVE\n' + POLICY['preserve'] + '\n\nMAY CHANGE\n' + POLICY['allow'] +
            '\nDeclared ground surface state: ' + entry['surface_state'] +
            '. Do not introduce an undeclared wet/dry change. Keep this photograph clearly NIGHT.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    analyze = commands.add_parser('analyze', help='Prepare a source-image VLM request on CPU')
    analyze.add_argument('image', type=Path)
    compose = commands.add_parser('compose', help='Allocate a style and prepare its VLM request')
    compose.add_argument('analysis_request', type=Path, help='Saved analyze command output')
    compose.add_argument('evidence', type=Path, help='Saved analysis response JSON')
    compose.add_argument('--style', choices=STYLES)
    compose.add_argument('--coverage', type=Path, help='Style counts: saved, mismatch, pending')
    compose.add_argument('--seed', type=int, default=42)
    compose.add_argument('--source-key', default='', help='Exact source ID for deterministic ties')
    render = commands.add_parser('render', help='Validate a saved composition and render its prompt')
    render.add_argument('request', type=Path, help='Saved compose command output')
    render.add_argument('response', type=Path, help='Saved VLM composition response JSON')
    args = parser.parse_args(argv)
    if args.command == 'analyze':
        result = analysis_request(args.image)
    elif args.command == 'compose':
        analysis = read_json(args.analysis_request)
        if analysis.get('phase') != 'analysis' or analysis.get('policy_version') != POLICY['version']:
            parser.error('Require an analysis request from this planning policy')
        source = analysis['source']
        if image_identity(source['path']) != source:
            parser.error('Exact source image changed since analysis')
        evidence = source_evidence(read_json(args.evidence))
        coverage = read_json(args.coverage) if args.coverage else {}
        style = args.style or select_style(evidence, coverage, seed=args.seed,
                                          source_key=args.source_key or source['sha256'])
        result = compose_request(evidence, style)
        result['source'] = source
    else:
        request = read_json(args.request)
        if request.get('phase') != 'compose' or request.get('policy_version') != POLICY['version']:
            parser.error('Require a request from this planning policy')
        source = request['source']
        if image_identity(source['path']) != source:
            parser.error('Exact source image changed since composition')
        evidence, style = request['source_evidence'], request['style_id']
        result = dict(source=source, style_id=style,
                      prompt=render_prompt(read_json(args.response), evidence, style),
                      policy_version=POLICY['version'], quality_audit_status='not_run',
                      eligible_for_training=False)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
