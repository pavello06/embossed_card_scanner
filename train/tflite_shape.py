"""Sets the default input shape of a .tflite model (standard library only):

    python tflite_shape.py model.tflite 1 37 29 1

The CNN is exported with a dynamic input (None, None, 1), so the converter
stores [1, 1, 1, 1] as its default shape. Runtimes that allocate tensors as
soon as the interpreter is created (flutter_litert does) then fail: the
convolutions cannot run on a 1x1 image. The shape signature stays dynamic,
so the app can still resize the input to any band.
"""
import struct
import sys


def _field(buf, table, index):
    vtable = table - struct.unpack_from('<i', buf, table)[0]
    if 4 + 2 * index >= struct.unpack_from('<H', buf, vtable)[0]:
        return None
    offset = struct.unpack_from('<H', buf, vtable + 4 + 2 * index)[0]
    return table + offset if offset else None


def _deref(buf, pos):
    return pos + struct.unpack_from('<I', buf, pos)[0]


def _vector(buf, table, index):
    """(start, length) of a vector field, or (None, 0) when absent."""
    pos = _field(buf, table, index)
    if pos is None:
        return None, 0
    vec = _deref(buf, pos)
    return vec + 4, struct.unpack_from('<I', buf, vec)[0]


def set_input_shape(model: bytes, shape, input_index=0) -> bytes:
    """Copy of [model] whose input [input_index] has default [shape]."""
    buf = bytearray(model)
    root = _deref(buf, 0)
    subgraphs, _ = _vector(buf, root, 2)  # Model.subgraphs
    subgraph = _deref(buf, subgraphs)
    tensors, _ = _vector(buf, subgraph, 0)  # SubGraph.tensors
    inputs, _ = _vector(buf, subgraph, 1)  # SubGraph.inputs
    tensor_index = struct.unpack_from('<i', buf, inputs + 4 * input_index)[0]
    tensor = _deref(buf, tensors + 4 * tensor_index)
    dims, rank = _vector(buf, tensor, 0)  # Tensor.shape
    if rank != len(shape):
        raise ValueError(f'input has rank {rank}, got shape {shape}')
    struct.pack_into(f'<{rank}i', buf, dims, *shape)
    return bytes(buf)


if __name__ == '__main__':
    path = sys.argv[1]
    data = set_input_shape(open(path, 'rb').read(), [int(d) for d in sys.argv[2:]])
    open(path, 'wb').write(data)
    print('wrote', path)
