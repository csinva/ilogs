"""Parse the header block into one record per page (arrays in stream order) with the shipped model's nats per field."""
import numpy as np, tail_lib as T, calendar
def records():
    lines, kind, nats, elen = T.load(); h = np.nonzero(kind == 'hdr')[0]
    R = dict(pid=[], rev=[], ts=[], user=[], uid=[], isip=[], n_pid=[], n_rev=[], n_ts=[], n_user=[], n_uid=[], restr=[])
    pid = 0; st = None
    for i in h:
        l = lines[i]; n = nats[i]
        if l[:1] == b'>':
            pid += int(l[1:]); R['pid'].append(pid); R['n_pid'].append(n); st = 'page'
            for k in ('rev', 'ts', 'user', 'uid', 'isip', 'n_rev', 'n_ts', 'n_user', 'n_uid', 'restr'): R[k].append(None if k in ('user', 'restr') else 0)
        elif l.startswith(b'id>'):
            if st == 'page': R['rev'][-1] = int(l[3:]); R['n_rev'][-1] = n; st = 'rev'
            else: R['uid'][-1] = int(l[3:]); R['n_uid'][-1] = n
        elif l.startswith(b'timestamp>'):
            a, b = l[10:-1].split(b':'); yy = int(a[:2]); ddd = int(a[2:]); s = int(b)
            R['ts'][-1] = calendar.timegm((yy + 2001, ddd // 31 + 1, ddd % 31 + 1, 0, 0, 0)) + s; R['n_ts'][-1] = n
        elif l.startswith(b'username>'): R['user'][-1] = l[9:-1]; R['n_user'][-1] = n
        elif l.startswith(b'ip>'): R['user'][-1] = l[3:-1]; R['isip'][-1] = 1; R['n_user'][-1] = n
        elif l.startswith(b'restrictions>'): R['restr'][-1] = l[13:-1]
    for k in R:
        if k not in ('user', 'restr'): R[k] = np.array(R[k], dtype=np.float64 if k.startswith('n_') else np.int64)
    return R
