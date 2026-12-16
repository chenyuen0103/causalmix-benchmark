"""Reversible table representations. Histograms retain multiplicity, not order."""
from collections import Counter
from decimal import Decimal, localcontext
from itertools import accumulate

ENCODINGS = ('raw', 'packed', 'histogram', 'dictionary')
FIELDS = ('field_widths', 'field_minima', 'field_decimal_places', 'dictionaries', 'code_widths')


def _map(packet, convert):
    return dict(packet, data=convert(packet['data']),
                interventions={k:convert(rows) for k,rows in packet['interventions'].items()})


def _bounds(widths):
    offsets = list(accumulate(widths, initial=0))
    return list(zip(offsets, offsets[1:]))


def pack(packet):
    nodes = packet['nodes']
    states = packet['metadata']['states']
    widths, minima, powers = [], [], []
    blocks = [packet['data'], *packet['interventions'].values()]
    with localcontext() as ctx:
        ctx.prec = 700  # accommodate the full decimal range of binary64 inputs
        for j,name in enumerate(nodes):
            if name in states:
                widths.append(len(str(packet['cardinalities'][name]-1)))
                minima.append(0)
                powers.append(0)
            else:
                values = [Decimal(str(r[j])) for block in blocks for r in block]
                power = max(4, max(-v.as_tuple().exponent for v in values))
                minimum = int(min(values).scaleb(power))
                widths.append(len(str(int(max(values).scaleb(power))-minimum)))
                minima.append(minimum)
                powers.append(power)

        def convert(rows):
            if not any(powers) and max(widths)==1:
                return [bytes(row).translate(_DIGITS).decode('ascii') for row in rows]
            return [''.join(str(int(Decimal(str(x)).scaleb(p))-m if p else x).zfill(w)
                            for x,w,m,p in zip(row,widths,minima,powers)) for row in rows]

        packed = _map(packet, convert)
        packed['field_widths'] = widths
        if any(powers):
            packed.update(field_minima=minima,field_decimal_places=powers)
        return packed


_DIGITS = bytes.maketrans(bytes(range(10)),b'0123456789')


def from_packed(packet, encoding):
    if encoding=='packed':
        return packet
    if encoding=='histogram':
        def histogram(rows):
            return [s if n==1 else [s,n] for s,n in sorted(Counter(rows).items())]
        return _map(packet, histogram)
    if encoding!='dictionary':
        raise ValueError('Expected a compact encoding')
    fields = packet['field_widths']
    bounds = _bounds([sum(fields[i:i+4]) for i in range(0,len(fields),4)])
    blocks = [packet['data'], *packet['interventions'].values()]
    dictionaries, widths, lookup = [], [], []
    for start,end in bounds:
        table = sorted({s[start:end] for block in blocks for s in block})
        width = len(str(len(table)-1))
        dictionaries.append(table)
        widths.append(width)
        lookup.append({s:str(i).zfill(width) for i,s in enumerate(table)})

    def convert(rows):
        return [''.join(d[s[i:j]] for d,(i,j) in zip(lookup,bounds)) for s in rows]

    return dict(_map(packet, convert), dictionaries=dictionaries, code_widths=widths)


def encode(packet, encoding):
    """Encode a raw CausalMix table using the full precision of its JSON numbers."""
    if encoding=='raw':
        return packet
    return from_packed(pack(packet), encoding)


def decode(packet, encoding):
    """Recover a raw table. Histogram rows are returned in packed sort order."""
    if encoding=='raw':
        return packet
    if encoding not in ENCODINGS:
        raise ValueError(encoding)
    widths = packet['field_widths']
    bounds = _bounds(widths)
    powers = packet.get('field_decimal_places',[0]*len(widths))
    minima = packet.get('field_minima',[0]*len(widths))
    if encoding=='dictionary':
        codes = _bounds(packet['code_widths'])
        tables = packet['dictionaries']

    def unpack(s):
        if encoding=='dictionary':
            s = ''.join(d[int(s[i:j])] for d,(i,j) in zip(tables,codes))
        if len(s)!=bounds[-1][1] or not s.isdigit():
            raise ValueError('Malformed packed row')
        if single_digit:
            return list(s.encode('ascii').translate(inverse))
        return [float(f'{int(s[i:j])+m}e-{p}') if p else int(s[i:j])
                for (i,j),p,m in zip(bounds,powers,minima)]

    single_digit = max(widths)==1 and not any(powers)
    inverse = bytes.maketrans(b'0123456789',bytes(range(10)))

    def convert(rows):
        if encoding!='histogram':
            return [unpack(s) for s in rows]
        result = []
        for entry in rows:
            s,count = (entry,1) if isinstance(entry,str) else entry
            row = unpack(s)
            result.extend(row.copy() for _ in range(count))
        return result

    return {k:v for k,v in _map(packet,convert).items() if k not in FIELDS}


def instruction(encoding, typed):
    intro = {
        'packed': 'Each string is one full sample.',
        'histogram': 'Each string is one full sample. [string,count] denotes repeated identical samples. Counts apply within each regime. Row order is arbitrary.',
        'dictionary': 'Each string represents one sample. Split it using code_widths. Each field is a zero-based index into the corresponding list in dictionaries. Concatenate the selected strings to recover the packed sample. Each dictionary covers four consecutive variables, or fewer in the last block.'
    }[encoding]
    scale = (' For column j, value = (integer field + field_minima[j]) / 10^field_decimal_places[j].'
             if typed else '')
    return (intro+' Read fixed-width decimal fields in nodes order using field_widths.'+scale+
            ' Categorical values are zero-based state indices. data holds observational samples. '
            'interventions groups samples by intervention target. Keep regimes distinct. '
            'The supplied metadata and intervention policy apply throughout.')
