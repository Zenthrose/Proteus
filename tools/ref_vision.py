#!/usr/bin/env python3
"""ref_vision.py - a float64 reference for the vision towers in this build.

It reads the weights straight out of the projector file, runs the tower of the
projector type in numpy double precision, and can compare its rows with the rows
the C tower dumps (MH_VISION_DUMP=<file> on --visioncheck).

  python3 tools/ref_vision.py <mmproj.gguf> <image> [--dump out.npy] [--cmp c.npy]

Only the towers gemma4v and kimivl are implemented here. The image must already
be the size the tower would pick, so no resampling is in the way of the compare.
"""
import os
import struct
import sys

DBG = os.environ.get('REF_DEBUG') == '1'


TRACE_DIR = None


def trace(tag, a):
    """Write one stage as float32, for a compare with the C tower's trace."""
    if not TRACE_DIR:
        return
    np.asarray(a, dtype=np.float32).reshape(-1).tofile(
        os.path.join(TRACE_DIR, 'ref_%s.f32' % tag))


def dbg(what, a):
    if not DBG:
        return
    a = np.asarray(a)
    print('  %-18s %-14s finite %s  min %.4f  max %.4f'
          % (what, str(a.shape), bool(np.isfinite(a).all()),
             float(np.nanmin(a)), float(np.nanmax(a))))

import numpy as np
from PIL import Image

# --- gguf ------------------------------------------------------------------

GGUF_FMT = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?',
            10: '<Q', 11: '<q', 12: '<d'}


class Gguf:
    def __init__(self, path):
        self.f = open(path, 'rb')
        f = self.f
        assert f.read(4) == b'GGUF'
        self.version = struct.unpack('<I', f.read(4))[0]
        n_t, n_k = self.u64(), self.u64()
        self.meta = {}
        for _ in range(n_k):
            k = self.s()
            self.meta[k] = self.val(struct.unpack('<I', f.read(4))[0])
        self.tensors = {}
        for _ in range(n_t):
            name = self.s()
            nd = self.u32()
            dims = [self.u64() for _ in range(nd)]
            ty = self.u32()
            off = self.u64()
            self.tensors[name] = (dims, ty, off)
        end = f.tell()
        self.align = int(self.meta.get('general.alignment', 32))
        self.data = (end + self.align - 1) // self.align * self.align

    def u32(self):
        return struct.unpack('<I', self.f.read(4))[0]

    def u64(self):
        return struct.unpack('<Q', self.f.read(8))[0]

    def s(self):
        n = self.u64()
        return self.f.read(n).decode('utf-8', 'replace')

    def val(self, t):
        f = self.f
        if t == 8:
            return self.s()
        if t == 9:
            at = self.u32()
            n = self.u64()
            if at == 8:
                return [self.s() for _ in range(n)]
            nbytes = n * struct.calcsize(GGUF_FMT[at])
            return np.frombuffer(f.read(nbytes), dtype=GGUF_FMT[at]).tolist()
        return struct.unpack(GGUF_FMT[t], f.read(struct.calcsize(GGUF_FMT[t])))[0]

    def raw(self, name):
        dims, ty, off = self.tensors[name]
        n = 1
        for d in dims:
            n *= d
        if ty == 0:      # f32
            nbytes = n * 4
        elif ty == 1:    # f16
            nbytes = n * 2
        elif ty == 30:   # bf16
            nbytes = n * 2
        elif ty == 8:    # q8_0: 32 values in 34 bytes
            nbytes = n // 32 * 34
        else:
            raise SystemExit('tensor %s has type %d, which this reference does not read'
                             % (name, ty))
        self.f.seek(self.data + off)
        return self.f.read(nbytes), ty

    def flat(self, name):
        """The tensor as one float64 array, ne0 fastest."""
        buf, ty = self.raw(name)
        if ty == 0:
            a = np.frombuffer(buf, dtype='<f4')
        elif ty == 1:
            a = np.frombuffer(buf, dtype='<f2').astype(np.float32)
        elif ty == 30:
            u = np.frombuffer(buf, dtype='<u2').astype(np.uint32) << 16
            a = u.view(np.float32)
        else:  # q8_0
            b = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 34)
            d = b[:, 0:2].copy().view('<f2').astype(np.float32)
            q = b[:, 2:].copy().view(np.int8).astype(np.float32)
            a = (q * d).reshape(-1)
        return a.astype(np.float64)

    def load(self, name):
        """The tensor as an [rows, ne0] float64 array, row 0 first."""
        dims = self.tensors[name][0]
        ne0 = dims[0]
        return self.flat(name).reshape(-1, ne0)

    def load_rows(self, name, width):
        """The tensor as rows of `width` values, which is not ne0 for a conv."""
        return self.flat(name).reshape(-1, width)

    def vec(self, name):
        return self.load(name).reshape(-1)


# --- the pieces both towers share ------------------------------------------

def rmsnorm(x, w, eps):
    r = 1.0 / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    y = x * r
    return y * w if w is not None else y


def layernorm(x, w, b, eps):
    m = x.mean(axis=-1, keepdims=True)
    v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def gelu(x):
    k = 0.7978845608028654
    return 0.5 * x * (1.0 + np.tanh(k * (x + 0.044715 * x ** 3)))


def softmax(a):
    a = a - a.max(axis=-1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=-1, keepdims=True)


def target_size(w, h, factor, max_pixels):
    wb = int(round(w / factor) * factor)
    hb = int(round(h / factor) * factor)
    wb = max(wb, factor)
    hb = max(hb, factor)
    px = wb * hb
    if px > max_pixels:
        beta = np.sqrt(w * h / max_pixels)
        wb = int(np.floor(w / beta / factor) * factor)
        hb = int(np.floor(h / beta / factor) * factor)
    elif px < 65536.0:
        beta = np.sqrt(65536.0 / (w * h))
        wb = int(np.ceil(w * beta / factor) * factor)
        hb = int(np.ceil(h * beta / factor) * factor)
    return max(wb, factor), max(hb, factor)


def load_image(path, tw, th):
    im = Image.open(path).convert('RGB')
    if im.size != (tw, th):
        raise SystemExit('the image is %dx%d but the tower wants %dx%d; give the tower '
                         'an image it does not resample' % (im.size + (tw, th)))
    return np.asarray(im, dtype=np.float64) / 255.0


def patches(img, mean, std, P, gw, gh, two_minus_one):
    """One row per patch, values in channel, y, x order."""
    C = None
    out = np.zeros((gh * gw, 3 * P * P))
    a = img
    if two_minus_one:
        a = (a - mean) / std * 2.0 - 1.0
    else:
        a = (a - mean) / std
    for py in range(gh):
        for px in range(gw):
            blk = a[py * P:(py + 1) * P, px * P:(px + 1) * P, :]     # P, P, 3
            out[py * gw + px] = blk.transpose(2, 0, 1).reshape(-1)
    return out


def clamps(g, base, shared):
    """The four limits of one matvec, from tensors named <base>.input_min and so on."""
    def get(suffix):
        name = base + suffix
        if name in g.tensors:
            shared[name] = g.vec(name)[0]
            return shared[name]
        return None
    return (get('.input_min'), get('.input_max'), get('.output_min'), get('.output_max'))


def cut(x, lo, hi):
    if lo is not None:
        x = np.maximum(x, lo)
    if hi is not None:
        x = np.minimum(x, hi)
    return x


def mv(x, w, bias, lo, hi, olo, ohi):
    y = cut(x, lo, hi) @ w.T
    if bias is not None:
        y = y + bias
    return cut(y, olo, ohi)


# --- gemma4v ---------------------------------------------------------------

def gemma4v(g, img, max_pixels):
    C = int(g.meta['clip.vision.embedding_length'])
    FF = int(g.meta['clip.vision.feed_forward_length'])
    L = int(g.meta['clip.vision.block_count'])
    NH = int(g.meta['clip.vision.attention.head_count'])
    P = int(g.meta['clip.vision.patch_size'])
    eps = float(g.meta['clip.vision.attention.layer_norm_epsilon'])
    mean = np.array(g.meta['clip.vision.image_mean'], dtype=np.float64)
    std = np.array(g.meta['clip.vision.image_std'], dtype=np.float64)
    std[std <= 0] = 1.0
    HD = C // NH
    merge = 3
    tw, th = target_size(img.shape[1], img.shape[0], P * merge, max_pixels)
    gw, gh = tw // P, th // P
    n = gw * gh
    own = {}   # the clamp values already read, for the report

    conv = g.load_rows('v.patch_embd.weight', 3 * P * P)
    x = patches(img, mean, std, P, gw, gh, True) @ conv.T
    # two tables of 10240 rows: columns first, then rows, looked up as they are
    pos = g.load('v.position_embd.weight')
    prows = pos.shape[0] // 2
    dbg('x conv', x)
    x = x.reshape(gh, gw, C)
    x = x + pos[np.arange(gw)][None, :, :] + pos[prows + np.arange(gh)][:, None, :]
    dbg('x pos', x)
    trace('x0', x)

    names = lambda l, s: 'v.blk.%d.%s' % (l, s)
    for l in range(L):
        ln1 = g.vec(names(l, 'ln1.weight'))
        qw, kw, vw = (g.load(names(l, 'attn_%s.weight' % t)) for t in 'qkv')
        qc, kc, vc = (clamps(g, names(l, 'attn_%s' % t), own) for t in 'qkv')
        oc = clamps(g, names(l, 'attn_out'), own)
        gc = clamps(g, names(l, 'ffn_gate'), own)
        uc = clamps(g, names(l, 'ffn_up'), own)
        dc = clamps(g, names(l, 'ffn_down'), own)
        h = rmsnorm(x, ln1, eps)
        dbg('L%d h' % l, h)
        dbg('L%d qlo' % l, qc)
        if l == 0:
            trace('h0', h)
        q = mv(h.reshape(n, C), qw, None, qc[0], qc[1], qc[2], qc[3]).reshape(gh, gw, NH, HD)
        k = mv(h.reshape(n, C), kw, None, kc[0], kc[1], kc[2], kc[3]).reshape(gh, gw, NH, HD)
        v = mv(h.reshape(n, C), vw, None, vc[0], vc[1], vc[2], vc[3]).reshape(gh, gw, NH, HD)
        if l == 0:
            trace('qraw0', q)
            trace('vraw0', v)
        qn = g.vec(names(l, 'attn_q_norm.weight'))
        kn = g.vec(names(l, 'attn_k_norm.weight'))
        q = rmsnorm(q, qn, eps)
        k = rmsnorm(k, kn, eps)
        v = rmsnorm(v, None, eps)
        # axial rope: each 32 value half turns with one axis, pairs (i, i+16)
        for half in range(2):
            base = half * (HD // 2)
            p = np.arange(gw)[None, :, None] if half == 0 else np.arange(gh)[:, None, None]
            i2 = np.arange(HD // 4)
            f = 100.0 ** (-2.0 * i2 / (HD / 2.0))
            a = p * f.reshape(1, 1, -1)
            c, s = np.cos(a)[:, :, None, :], np.sin(a)[:, :, None, :]
            for vv in (q, k):
                x0 = vv[..., base:base + HD // 4].copy()
                x1 = vv[..., base + HD // 4:base + HD // 2].copy()
                vv[..., base:base + HD // 4] = x0 * c - x1 * s
                vv[..., base + HD // 4:base + HD // 2] = x0 * s + x1 * c
        dbg('L%d q' % l, q)
        if l == 0:
            trace('q0', q.reshape(n, C))
            trace('k0', k.reshape(n, C))
            trace('v0', v.reshape(n, C))
        q = q.reshape(n, NH, HD).transpose(1, 0, 2)
        k = k.reshape(n, NH, HD).transpose(1, 0, 2)
        v = v.reshape(n, NH, HD).transpose(1, 0, 2)
        att = softmax(np.einsum('hqd,hkd->hqk', q, k))          # no scale of any kind
        ao = np.einsum('hqk,hkd->hqd', att, v).transpose(1, 0, 2).reshape(n, C)
        ao = mv(ao, g.load(names(l, 'attn_out.weight')), None, oc[0], oc[1], oc[2], oc[3])
        if l == 0:
            trace('ao0', ao)
        x = x.reshape(n, C) + rmsnorm(ao, g.vec(names(l, 'attn_post_norm.weight')), eps)
        if l == 0:
            trace('attn0', x)
        h = rmsnorm(x, g.vec(names(l, 'ln2.weight')), eps)
        gate = mv(h, g.load(names(l, 'ffn_gate.weight')), None, gc[0], gc[1], gc[2], gc[3])
        up = mv(h, g.load(names(l, 'ffn_up.weight')), None, uc[0], uc[1], uc[2], uc[3])
        act = gelu(gate) * up
        if l == 0:
            # the C tower clamps the input of the down matvec, so the trace has it too
            trace('gate0', cut(act, dc[0], dc[1]))
        ff = mv(act, g.load(names(l, 'ffn_down.weight')), None,
                dc[0], dc[1], dc[2], dc[3])
        x = x + rmsnorm(ff, g.vec(names(l, 'ffn_post_norm.weight')), eps)
        trace('layer%02d' % l, x)
        x = x.reshape(gh, gw, C)

    ow, oh = gw // merge, gh // merge
    scale = np.sqrt(C) / (merge * merge)
    pool = np.zeros((oh, ow, C))
    for dy in range(merge):
        for dx in range(merge):
            pool += x[dy::merge, dx::merge, :][:oh, :ow, :]
    pool = pool.reshape(oh * ow, C) * scale
    trace('pooled', pool)
    h = rmsnorm(pool, None, eps)
    oc = clamps(g, 'mm.input_projection', own)
    rows = mv(h, g.load('mm.input_projection.weight'), None, oc[0], oc[1], oc[2], oc[3])
    trace('rows', rows)
    return rows


# --- kimivl ----------------------------------------------------------------

def kimivl(g, img, max_pixels):
    C = int(g.meta['clip.vision.embedding_length'])
    FF = int(g.meta['clip.vision.feed_forward_length'])
    L = int(g.meta['clip.vision.block_count'])
    NH = int(g.meta['clip.vision.attention.head_count'])
    P = int(g.meta['clip.vision.patch_size'])
    merge = int(g.meta['clip.vision.projector.scale_factor'])
    eps = float(g.meta['clip.vision.attention.layer_norm_epsilon'])
    mean = np.array(g.meta['clip.vision.image_mean'], dtype=np.float64)
    std = np.array(g.meta['clip.vision.image_std'], dtype=np.float64)
    std[std <= 0] = 1.0
    HD = C // NH
    tw, th = target_size(img.shape[1], img.shape[0], P * merge, max_pixels)
    gw, gh = tw // P, th // P
    n = gw * gh
    m = (gw // merge) * (gh // merge)
    mrow = C * merge * merge

    conv = g.load_rows('v.patch_embd.weight', 3 * P * P)
    x = patches(img, mean, std, P, gw, gh, False) @ conv.T
    x = x + g.vec('v.patch_embd.bias')

    # the 64x64 grid, read with bilinear weights that do not pin the corners
    grid = g.load('v.position_embd.weight').reshape(-1, C)
    side = int(round(np.sqrt(grid.shape[0])))
    for py in range(gh):
        fy = (py + 0.5) * side / gh - 0.5
        y0 = min(max(int(np.floor(fy)), 0), side - 1)
        y1 = min(y0 + 1, side - 1)
        wy = fy - y0
        for px in range(gw):
            fx = (px + 0.5) * side / gw - 0.5
            x0 = min(max(int(np.floor(fx)), 0), side - 1)
            x1 = min(x0 + 1, side - 1)
            wx = fx - x0
            a = grid[y0 * side + x0] + (grid[y0 * side + x1] - grid[y0 * side + x0]) * wx
            b = grid[y1 * side + x0] + (grid[y1 * side + x1] - grid[y1 * side + x0]) * wx
            x[py * gw + px] += a + (b - a) * wy
    x = x.reshape(n, C)
    trace('x0', x)

    for l in range(L):
        b = lambda s: g.vec('v.blk.%d.%s' % (l, s))
        h = layernorm(x, b('ln1.weight'), b('ln1.bias'), eps)
        if l == 0:
            trace('h0', h)
        q = h @ g.load('v.blk.%d.attn_q.weight' % l).T + b('attn_q.bias')
        if l == 0:
            trace('qraw0', q)
        k = h @ g.load('v.blk.%d.attn_k.weight' % l).T + b('attn_k.bias')
        v = h @ g.load('v.blk.%d.attn_v.weight' % l).T + b('attn_v.bias')
        q = q.reshape(n, NH, HD)
        k = k.reshape(n, NH, HD)
        # plain 2D rope: the first 36 values turn with the column, the rest with
        # the row, in adjacent pairs
        for half in range(2):
            base = half * (HD // 2)
            p = np.array([(i % gw) if half == 0 else (i // gw) for i in range(n)], dtype=np.float64)
            i2 = np.arange(HD // 4)
            f = 10000.0 ** (-2.0 * i2 / (HD / 2.0))
            a = p[:, None] * f[None, :]
            c, s = np.cos(a)[:, None, :], np.sin(a)[:, None, :]
            for vv in (q, k):
                # adjacent pairs: (base + 2i, base + 2i + 1)
                x0 = vv[:, :, base:base + HD // 2:2].copy()
                x1 = vv[:, :, base + 1:base + HD // 2:2].copy()
                vv[:, :, base:base + HD // 2:2] = x0 * c - x1 * s
                vv[:, :, base + 1:base + HD // 2:2] = x0 * s + x1 * c
        if l == 0:
            trace('q0', q.reshape(n, C))
            trace('k0', k.reshape(n, C))
        q = q.transpose(1, 0, 2)
        k = k.transpose(1, 0, 2)
        v = v.reshape(n, NH, HD).transpose(1, 0, 2)
        att = softmax(np.einsum('hqd,hkd->hqk', q, k) / np.sqrt(HD))
        ao = np.einsum('hqk,hkd->hqd', att, v).transpose(1, 0, 2).reshape(n, C)
        if l == 0:
            trace('ao0', ao)
        x = x + ao @ g.load('v.blk.%d.attn_out.weight' % l).T + b('attn_out.bias')
        if l == 0:
            trace('attn0', x)
        h = layernorm(x, b('ln2.weight'), b('ln2.bias'), eps)
        up = gelu(h @ g.load('v.blk.%d.ffn_up.weight' % l).T + b('ffn_up.bias'))
        if l == 0:
            trace('ff0', up)
        x = x + up @ g.load('v.blk.%d.ffn_down.weight' % l).T + b('ffn_down.bias')
        trace('layer%02d' % l, x)

    h = layernorm(x, g.vec('v.post_ln.weight'), g.vec('v.post_ln.bias'), eps)
    trace('postln', h)

    ow = gw // merge
    mg = np.zeros((m, mrow))
    for oy in range(gh // merge):
        for ox in range(ow):
            for dy in range(merge):
                for dx in range(merge):
                    at = (oy * merge + dy) * gw + (ox * merge + dx)
                    mg[oy * ow + ox, (dy * merge + dx) * C:(dy * merge + dx + 1) * C] = h[at]
    trace('merged', mg)
    iw, ib = g.vec('mm.input_norm.weight'), g.vec('mm.input_norm.bias')
    for i in range(m):
        for c in range(merge * merge):
            at = slice(c * C, (c + 1) * C)
            mg[i, at] = layernorm(mg[i, at], iw, ib, 1e-5)
    y = gelu(mg @ g.load('mm.1.weight').T + g.vec('mm.1.bias'))
    rows = y @ g.load('mm.2.weight').T + g.vec('mm.2.bias')
    trace('rows', rows)
    return rows


# --- main ------------------------------------------------------------------

def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    path, image = sys.argv[1], sys.argv[2]
    dump = cmp_to = cmp_traces = None
    max_pixels = 768 * 768
    args = sys.argv[3:]
    i = 0
    while i < len(args):
        if args[i] == '--dump':
            dump = args[i + 1]
            i += 2
        elif args[i] == '--cmp':
            cmp_to = args[i + 1]
            i += 2
        elif args[i] == '--max-pixels':
            max_pixels = int(args[i + 1])
            i += 2
        elif args[i] == '--trace-dir':
            global TRACE_DIR
            TRACE_DIR = args[i + 1]
            i += 2
        elif args[i] == '--cmp-traces':
            cmp_traces = args[i + 1]
            i += 2
        else:
            raise SystemExit('unknown argument %s' % args[i])

    g = Gguf(path)
    kind = g.meta.get('clip.vision.projector_type') or g.meta.get('clip.projector_type')
    P = int(g.meta['clip.vision.patch_size'])
    merge = int(g.meta['clip.vision.projector.scale_factor']) if kind == 'kimivl' else 3
    im = Image.open(image).convert('RGB')
    tw, th = target_size(im.size[0], im.size[1], P * merge, max_pixels)
    img = load_image(image, tw, th)
    print('tower %s, image %dx%d, patches %dx%d'
          % (kind, tw, th, tw // P, th // P))

    rows = gemma4v(g, img, max_pixels) if kind == 'gemma4v' else kimivl(g, img, max_pixels)
    print('rows %dx%d' % rows.shape)
    print('row 0 first 8: %s' % np.array2string(rows[0][:8], precision=5, suppress_small=True))
    print('sum of |row values|: %.4f' % np.abs(rows).sum())
    if dump:
        np.save(dump, rows)
        print('wrote %s' % dump)
    if cmp_traces:
        # every stage the C tower wrote, against the same stage of this run
        bad = 0
        for name in sorted(os.listdir(cmp_traces)):
            if not name.endswith('.f32') or name.startswith('ref_'):
                continue
            tag = name[:-4]
            refp = os.path.join(cmp_traces, 'ref_%s.f32' % tag)
            if not os.path.exists(refp):
                print('  %-9s no reference stage' % tag)
                continue
            c = np.fromfile(os.path.join(cmp_traces, name), dtype=np.float32)
            r = np.fromfile(refp, dtype=np.float32)
            if c.size != r.size:
                print('  %-9s size %d against %d' % (tag, c.size, r.size))
                bad = 1
                continue
            d = np.abs(c.astype(np.float64) - r.astype(np.float64))
            rel = d.max() / max(1e-12, np.abs(c).max())
            flag = '' if rel < 2e-3 else '   <-- differs'
            print('  %-9s n %-8d max abs %.3e  max rel %.3e%s'
                  % (tag, c.size, d.max(), rel, flag))
            if rel >= 2e-3:
                bad = 1
        print('traces: %s' % ('MISMATCH' if bad else 'ok'))
        return 0 if not bad else 1
    if cmp_to:
        # the C dump is a raw run of float32 values, rows one after the other
        c = np.fromfile(cmp_to, dtype=np.float32).astype(np.float64)
        if c.size != rows.size:
            print('SIZE MISMATCH: C %d values, ref %d' % (c.size, rows.size))
            return 1
        c = c.reshape(rows.shape)
        d = np.abs(c - rows)
        rel = d.max() / max(1e-12, np.abs(c).max())
        print('max abs diff %.3e, max rel diff %.3e, mean abs diff %.3e'
              % (d.max(), rel, d.mean()))
        bad = np.unravel_index(int(d.argmax()), d.shape)
        print('worst at %s: C %.6f, ref %.6f' % (bad, c[bad], rows[bad]))
        print('result: %s' % ('ok' if rel < 1e-3 else 'MISMATCH'))
        return 0 if rel < 1e-3 else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
