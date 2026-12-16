"""Select frozen sample prefixes before computing any encoding statistics."""


from .encoding import ENCODINGS


def resolve(group, encoding, paper, N, M):
    """Return the effective arm, encoding and optional subsampling budget."""
    if encoding not in ENCODINGS:
        raise ValueError('Unknown encoding')
    if N is None and M is None:
        return group, encoding, None
    if paper or group != 'tables':
        raise ValueError('N and M apply only to non-archived table inputs')
    N = 500 if N is None else N
    M = 32 if M is None else M
    for key, value, limit in [('N', N, 500), ('M', M, 32)]:
        if type(value) is not int or not 0 <= value <= limit:
            raise ValueError(f'{key} must be an integer from 0 to {limit}')
    if (N, M) == (0, 0):
        return 'metadata', 'raw', None
    return group, encoding, None if (N, M) == (500, 32) else (N, M)


def select(packet, N, M):
    """Slice each regime independently. Keep empty target arrays and metadata."""
    return dict(packet, data=packet['data'][:N],
                interventions={k:rows[:M] for k,rows in packet['interventions'].items()})


def instructions(system, N, M):
    """Describe the available regimes without changing the response contract."""
    opening, body, output = system.split('\n\n')
    opening = opening.replace('the supplied observations, known-target interventions,',
                              'the available evidence')
    if N == 0:
        evidence = (f'Only interventional samples are supplied ({M} per target). '
                    'The observational data array is empty.')
    elif M == 0:
        evidence = (f'Only observational samples are supplied ({N} total). '
                    'All intervention arrays are empty. The policy describes the design only.')
    else:
        evidence = (f'The input contains {N} observational samples and '
                    f'{M} interventional samples per target.')
    body = body.replace('the complete raw', 'raw').replace(
        ' All supplied rows are included without subsampling or truncation.', '')
    body = body.replace('The data array contains observational rows. Each interventions entry contains '
                        'full-system rows from the intervention targeting its dictionary key; '
                        'retain these regime distinctions.',
                        'The data array is for observations. Intervention keys identify targets.')
    body = body.replace('data holds observational samples. interventions groups samples by intervention target.',
                        'The data array is for observations. Intervention keys identify targets.')
    return '\n\n'.join((opening, evidence+' '+body, output))
