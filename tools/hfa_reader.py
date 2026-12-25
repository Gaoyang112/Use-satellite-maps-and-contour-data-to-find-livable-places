"""Minimal pure-Python reader for ERDAS IMAGINE HFA (.img) DEM tiles.

Reads ASTER GDEM V3 .img files (optionally inside .zip) without GDAL.
Implements HFA entry tree, RasterDMS block table, and HFA RLE decompression
following the GDAL HFA driver specification.
"""
import math
import struct
import zipfile
import numpy as np


def entry_at(data, pos):
    if pos <= 0 or pos + 120 > len(data):
        return None
    nums = struct.unpack_from('<6i', data, pos)
    name = data[pos + 24:pos + 88].split(b'\0', 1)[0].decode('ascii', 'replace')
    typ = data[pos + 88:pos + 120].split(b'\0', 1)[0].decode('ascii', 'replace')
    return dict(pos=pos, next=nums[0], prev=nums[1], parent=nums[2],
                child=nums[3], dataPos=nums[4], dataSize=nums[5],
                name=name, typ=typ)


def walk(data, pos):
    out, seen = [], set()
    while pos and pos not in seen:
        seen.add(pos)
        e = entry_at(data, pos)
        if e is None:
            break
        out.append(e)
        if e['child']:
            out.extend(walk(data, e['child']))
        pos = e['next']
    return out


def _read_packed_values(buf, offset, num_bits, count):
    """GDAL HFA bit_unpack: big-endian byte order for 16/32-bit values."""
    out = np.empty(count, dtype=np.int64)
    if num_bits == 0:
        out[:] = 0
        return out
    bitpos = 0
    for i in range(count):
        if num_bits in (1, 2, 4):
            byte = buf[offset + (bitpos >> 3)]
            shift = 8 - num_bits - (bitpos & 7)
            mask = (1 << num_bits) - 1
            out[i] = (byte >> shift) & mask
            bitpos += num_bits
        elif num_bits == 8:
            out[i] = buf[offset + i]
        elif num_bits == 16:
            out[i] = (buf[offset + 2 * i] << 8) | buf[offset + 2 * i + 1]
        elif num_bits == 32:
            j = offset + 4 * i
            out[i] = (buf[j] << 24) | (buf[j + 1] << 16) | (buf[j + 2] << 8) | buf[j + 3]
        else:
            raise ValueError('unsupported num_bits=%d' % num_bits)
    return out


def uncompress_block(cdata, max_pixels):
    if len(cdata) < 13:
        raise ValueError('compressed block too short')
    data_min = struct.unpack_from('<I', cdata, 0)[0]
    num_runs = struct.unpack_from('<i', cdata, 4)[0]
    data_offset = struct.unpack_from('<i', cdata, 8)[0]
    num_bits = cdata[12]

    if num_runs == -1:
        vals = _read_packed_values(cdata, 13, num_bits, max_pixels) + data_min
        return vals.astype(np.int32)

    counts = []
    p = 13
    for _ in range(num_runs):
        tag = cdata[p]
        nbytes = 1 + (tag >> 6)
        cnt = tag & 0x3f
        for k in range(1, nbytes):
            cnt = cnt * 256 + cdata[p + k]
        counts.append(cnt)
        p += nbytes
    assert p == data_offset, 'counts/values boundary mismatch: %d != %d' % (p, data_offset)

    vals = _read_packed_values(cdata, data_offset, num_bits, num_runs) + data_min
    out = np.repeat(vals, counts).astype(np.int32)
    if len(out) < max_pixels:
        out = np.pad(out, (0, max_pixels - len(out)), constant_values=-32768)
    return out[:max_pixels]


def _cstr_at(data, base, ptr):
    if ptr <= 0 or base + ptr >= len(data):
        return ''
    raw = data[base + ptr:base + ptr + 128].split(b'\0', 1)[0]
    return raw.decode('ascii', 'replace')


class HfaTile:
    def __init__(self, path):
        if path.lower().endswith('.zip'):
            with zipfile.ZipFile(path) as z:
                inner = z.namelist()[0]
                self.data = z.read(inner)
                self.name = inner
        else:
            with open(path, 'rb') as f:
                self.data = f.read()
            self.name = path.split('\\')[-1].split('/')[-1]
        d = self.data
        hpos = struct.unpack_from('<i', d, 0x10)[0]
        root = struct.unpack_from('<i', d, hpos + 8)[0]
        self.entries = walk(d, root)
        by_name = {e['name']: e for e in self.entries}
        band = by_name['Band_1']
        w, h = struct.unpack_from('<2i', d, band['dataPos'])
        layer_type, pixel_type = struct.unpack_from('<2H', d, band['dataPos'] + 8)
        bx, by = struct.unpack_from('<2i', d, band['dataPos'] + 12)
        self.width, self.height = w, h
        self.pixel_type = pixel_type
        self.block_x, self.block_y = bx, by
        self.dtype_bytes = {5: 2, 6: 2, 8: 4, 9: 4, 3: 1, 4: 1, 7: 4}[pixel_type]
        self.nb_x = math.ceil(w / bx)
        self.nb_y = math.ceil(h / by)
        self.nblocks = self.nb_x * self.nb_y

        dms = by_name['RasterDMS']
        rd = d[dms['dataPos']:dms['dataPos'] + dms['dataSize']]
        self.num_virtual_blocks = struct.unpack_from('<i', rd, 0)[0]
        self.num_objects_per_block = struct.unpack_from('<i', rd, 4)[0]
        self.global_compression = struct.unpack_from('<h', rd, 12)[0]
        table_off = 24
        assert self.num_virtual_blocks == self.nblocks, \
            'block count mismatch: %d vs %d' % (self.num_virtual_blocks, self.nblocks)
        self.blocks = []
        for i in range(self.nblocks):
            off, size, logvalid, comp = struct.unpack_from('<IIHI', rd, table_off + i * 14)
            self.blocks.append((off, size, logvalid, comp))

        mi = by_name.get('Map_Info')
        self.map_info = None
        if mi:
            md = d[mi['dataPos']:mi['dataPos'] + mi['dataSize']]
            ul = struct.unpack_from('<2d', md, 20)
            lr = struct.unpack_from('<2d', md, 44)
            ps = struct.unpack_from('<2d', md, 68)
            self.map_info = dict(upper_left=ul, lower_right=lr, pixel_size=ps,
                                 units=_cstr_at(md, 0, struct.unpack_from('<i', md, 0)[0]))

    def read(self):
        dtype = np.int16 if self.dtype_bytes == 2 else (np.int32 if self.dtype_bytes == 4 else np.uint8)
        arr = np.full((self.height, self.width), -32768, dtype=np.int32)
        bx, by = self.block_x, self.block_y
        raw_pixels = bx * by
        for i, (off, size, logvalid, comp) in enumerate(self.blocks):
            if not logvalid or off == 0:
                continue
            nb = i % self.nb_x
            bb = i // self.nb_x
            y0, x0 = bb * by, nb * bx
            h = min(by, self.height - y0)
            w = min(bx, self.width - x0)
            raw = self.data[off:off + size]
            if comp:
                vals = uncompress_block(raw, raw_pixels)
            else:
                vals = np.frombuffer(raw, dtype=dtype, count=raw_pixels).astype(np.int32)
            arr[y0:y0 + h, x0:x0 + w] = vals.reshape(by, bx)[:h, :w]
        return arr


if __name__ == '__main__':
    import sys
    t = HfaTile(sys.argv[1])
    print('tile:', t.name, 'size:', t.width, 'x', t.height, 'pixel_type:', t.pixel_type,
          'block:', t.block_x, 'x', t.block_y, 'blocks:', t.nblocks,
          'global_compression:', t.global_compression)
    print('map_info:', t.map_info)
    a = t.read()
    v = a[a != -32768]
    print('elevation: min=%d max=%d mean=%.1f valid=%d/%d' % (v.min(), v.max(), v.mean(), v.size, a.size))
    print('sample center 5x5:\n', a[a.shape[0] // 2 - 2:a.shape[0] // 2 + 3,
                                  a.shape[1] // 2 - 2:a.shape[1] // 2 + 3])
