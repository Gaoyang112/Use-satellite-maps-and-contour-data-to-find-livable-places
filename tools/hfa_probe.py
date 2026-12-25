import struct, sys, zipfile

def entry_at(data, pos):
    if pos == 0 or pos + 120 > len(data):
        return None
    nums = struct.unpack_from('<6i', data, pos)
    name = data[pos+24:pos+88].split(b'\0', 1)[0].decode('ascii', 'replace')
    typ = data[pos+88:pos+120].split(b'\0', 1)[0].decode('ascii', 'replace')
    return dict(pos=pos, next=nums[0], prev=nums[1], parent=nums[2],
                child=nums[3], dataPos=nums[4], dataSize=nums[5],
                name=name, typ=typ)

def walk(data, pos, depth=0, out=None):
    if out is None:
        out = []
    seen = set()
    while pos and pos not in seen:
        seen.add(pos)
        e = entry_at(data, pos)
        if e is None:
            break
        e['depth'] = depth
        out.append(e)
        if e['child']:
            walk(data, e['child'], depth + 1, out)
        pos = e['next']
    return out

def main(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        inner = z.namelist()[0]
        data = z.read(inner)
    header_pos = struct.unpack_from('<i', data, 0x10)[0]
    version, freelist = struct.unpack_from('<2i', data, header_pos)
    root_pos = struct.unpack_from('<i', data, header_pos + 8)[0]
    entry_hdr_len = struct.unpack_from('<h', data, header_pos + 12)[0]
    dict_pos = struct.unpack_from('<i', data, header_pos + 14)[0]
    print(f'file={inner} size={len(data)} headerPos={header_pos} version={version} '
          f'root={root_pos} entryHdrLen={entry_hdr_len} dictPos={dict_pos}')
    entries = walk(data, root_pos)
    print(f'entries={len(entries)}')
    for e in entries:
        if e['name'] in ('Band_1', 'Eimg_Layer', 'RasterDMS', 'Ehfa_Layer', 'Map_Info') or e['depth'] <= 2:
            print('  ' * e['depth'] + f"{e['name']} [{e['typ']}] pos={e['pos']} "
                  f"dataPos={e['dataPos']} dataSize={e['dataSize']} child={e['child']}")
            if e['name'] == 'RasterDMS':
                d = data[e['dataPos']:e['dataPos'] + min(e['dataSize'], 64)]
                print('    head hex:', d.hex())
                print('    head txt:', ''.join(chr(b) if 32 <= b < 127 else '.' for b in d))

if __name__ == '__main__':
    main(sys.argv[1])
