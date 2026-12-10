"""Compare adapted native 4x inference with pinned original MMagic forward code.

An explicit local upstream checkout is required. Only exact reviewed source
hashes are accepted; no download or unverified dynamic code loading occurs.
MMEngine registration/logging and MMCV's no-norm Conv/ReLU wrapper are replaced
by their inference-only equivalents, with the original forward methods retained.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PINS = {
    'mmagic/models/editors/basicvsr/basicvsr_net.py': 'fbe7f1c5add38df66458a54ed4d6f1da9ef623708705a97e026a72453f9ec8a0',
    'mmagic/models/utils/flow_warp.py': 'f87e93eb830818a80572a7c2b492150a42b1e9eb9a2cd7deecba2abdbacf18fa',
    'mmagic/models/archs/sr_backbone.py': 'ad0ca58da2093bc14f00afc64825631c0fabb1d12431f93ebe0cd4be9c2b7a51',
    'mmagic/models/archs/upsample.py': '32201c70d3857c03e0d3ba10ad0f9c4ab75a6e81e7b812283aeb98b7e88b2d52',
}


def reference_class(upstream):
    import torch
    from neural.basicvsr_architecture import ConvModule, make_layer
    environment = {'torch': torch, 'nn': torch.nn, 'F': torch.nn.functional,
                   'Tensor': torch.Tensor, 'BaseModule': torch.nn.Module,
                   'ConvModule': ConvModule, 'make_layer': make_layer,
                   'default_init_weights': lambda *args, **kwargs: None,
                   'WARNING': 30, 'print_log': lambda *args, **kwargs: None}
    selected = {'flow_warp', 'ResidualBlockNoBN', 'PixelShufflePack', 'BasicVSRNet',
                'ResidualBlocksWithInputConv', 'SPyNet', 'SPyNetBasicModule'}
    order = list(PINS)[1:] + [list(PINS)[0]]
    for relative in order:
        source = (Path(upstream) / relative).read_bytes()
        if hashlib.sha256(source).hexdigest() != PINS[relative]:
            raise ValueError(f'upstream source checksum mismatch: {relative}')
        tree = ast.parse(source, filename=relative)
        nodes = []
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in selected:
                node.decorator_list = []
                nodes.append(node)
        # Strictly pinned, inspected upstream definitions; imports and unrelated
        # top-level code are excluded. Function bodies are not rewritten.
        exec(compile(ast.Module(body=nodes, type_ignores=[]), relative, 'exec'), environment)
    return environment['BasicVSRNet']


def verify(upstream, weights, output):
    import torch
    from neural.sr_backend import create_backend
    from neural.model_registry import verify_weights
    path = Path(output)
    if path.exists():
        raise FileExistsError('source verification report already exists')
    torch.set_num_threads(2)
    spec = verify_weights('basicvsr-reds4-x2', weights)
    adapted = create_backend(spec.model_id, weights, tile=0).model
    original = reference_class(upstream)(mid_channels=64, num_blocks=30, spynet_pretrained=None).eval()
    state = torch.load(weights, map_location='cpu', weights_only=True)['state_dict']
    original.load_state_dict({key[len('generator.'):]: value for key, value in state.items()}, strict=True)
    generator = torch.Generator().manual_seed(1729)
    frame = torch.rand((1, 3, 3, 64, 64), generator=generator)
    mirror_half = torch.rand((1, 2, 3, 64, 64), generator=generator)
    cases = {'three_independent_frames': frame,
             'four_mirror_extended_frames': torch.cat((mirror_half, mirror_half.flip(1)), dim=1)}
    rows = []
    with torch.inference_mode():
        for name, inputs in cases.items():
            started = time.perf_counter()
            expected, actual = original(inputs), adapted(inputs)
            maximum = float((expected - actual).abs().max())
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
            rows.append({'case': name, 'input_shape': list(inputs.shape), 'output_shape': list(actual.shape),
                         'max_absolute_float32_error': maximum, 'seconds': time.perf_counter() - started})
    report = {'schema_version': 1, 'source_commit': '0a560bba9b79ebe78574e1d4cbbdd0e798e63568',
              'source_hashes': PINS, 'checkpoint_sha256': spec.sha256, 'state_tensor_count': len(state),
              'scope': 'original native 4x forward parity on two small CPU inputs; not temporal-window quality or GPU validation',
              'wrappers': 'original forward methods; no-norm Conv/ReLU wrapper and framework-free BaseModule; training initialization omitted before strict weight load',
              'torch_version': torch.__version__, 'precision': 'fp32', 'device': 'cpu', 'threads': 2,
              'cases': rows, 'passed': True}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=Path('models/basicvsr_reds4_20120409-0e599677.pth'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify(args.upstream, args.weights, args.output)
