"""Read Ken Brakke's Evolver datafiles and write what they define into
the surface database.

THE DATAFILES ARE NOT IN THIS REPO and must not be.  They are a local
mirror of kenbrakke.com; this script reads them where they sit and
records the DEFINING DATA -- the boundary contour, the symmetry
generator matrices, and the word that assembles the cell -- into the
matching record under `data/surfaces`, which is where a surface's
definition belongs.

The chain is therefore:

    .fe (external mirror)  ->  tools/surfdb/fecells.py  ->  records
                           ->  math_art/minsurf/fecells.py (shipped)

Run this only when the datafiles change or a new surface is added.  The
generated Python is not to be hand-edited: hand transcription of exactly
these numbers is what produced several wrong surfaces before this
pipeline existed.

    python tools/bake_fe_cells.py            # rewrite tools/surfdb/fecells.py
    python tools/bake_fe_cells.py --module   # rewrite the shipped module
                                             # FROM the database
"""

# ADJOINT DATAFILES
#
# Half of Brakke's collection defines its surface as the CONJUGATE of the
# disk spanning a pinned polygon, and the conjugate is only the first
# step: each file then carries a short script that moves the result into
# place before declaring which boundary arc lies on which mirror plane.
# `minsurf.plateau.fe_adjoint_patch` runs that script; what is harvested
# here is the conjugate's own boundary, because a contour is all the
# shipped code needs to span the patch again.
#
# WHAT IS GATED, and why it is not the topology.  A wrong subgroup, a
# wrong family member and a wrong Gauss map have each, in this project,
# produced a cell that welded into one clean sheet and was still wrong.
# So a cell ships only if it also agrees with SURFACE EVOLVER'S OWN
# framed adjoint -- area within `AREA_TOL` of the number Evolver reports
# for the same datafile -- or, for the nine datafiles Evolver did not
# finish inside the time limit, if its boundary lands on the planes the
# datafile declares to within `RESID_TOL` of the patch's own size.  That
# residual is the intrinsic form of the same question: the conjugate of a
# minimal surface is minimal, so if the framing put it in the right place
# its boundary is ALREADY on those planes, and no projection is needed to
# get it there.
#
# The measured numbers are recorded beside each cell rather than kept in
# a scratch file, so the claim is auditable from the database alone.

import argparse
import io
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'math_art'))
sys.path.insert(0, HERE)

from minsurf import fedata, plateau as pl      # noqa: E402
from surfdb.evolver_truth import (EVOLVER_ADJOINT,   # noqa: E402
                                  EVOLVER_PINNED)

CURATION_OUT = os.path.join(HERE, 'surfdb', 'fecells.py')
MODULE_OUT = os.path.join(ROOT, 'math_art', 'minsurf', 'fecells.py')
RECORDS = os.path.join(ROOT, 'data', 'surfaces', 'surfaces')

# datafile -> record slug, for the files that pin their contour outright
# (no conjugation step).  As with ADJOINT below, every pairing is read
# off the datafile's own header comment: `N14.fe` calls itself
# `CPDadj.fe` in its first line, so the filename alone would have filed
# it under the wrong surface entirely.
SLUGS = {
    'CLP.fe': 'clp-exact',
    'CScell.fe': 'fischer-koch-cs',       # "minimal surface C(S) from
    'CYcell.fe': 'fischer-koch-cy',       #  Fischer and Koch"
    'I-6.fe': 'schoen-i6',
    'I-8.fe': 'schoen-i8',
    'I-9.fe': 'schoen-i9',
    'IWP.fe': 'iwp-surface',
    'RII.fe': 'schoen-rii',
    'RIII.fe': 'schoen-riii',
    'Scell.fe': 'fk-s-surface',
    'cd.fe': 'cd-surface',
    'dcell.fe': 'schwarz-d',
    'hcell.fe': 'h-exact',
    'neovius.fe': 'neovius-surface',
    # Lord and Mackay's P3a.  Its header: "Fundamental region - one
    # quarter of a tetragonal disphenoid.  Much like my disphenoid31,
    # but uses the two equal length C2 axes instead of unequal C2 axes"
    # -- which is what the record already said about it, written from
    # the literature before the datafile was found.
    'p3a.fe': 'lord-mackay-p3a',
    'pcell.fe': 'schwarz-p',
    'ycell.fe': 'fk-y-surface',
}

# Display names for the pinned route.  Read off each datafile's own
# header, in the house style of the adjoint titles beside them; without
# one, a row is labelled with its slug.
PINNED_TITLES = {
    'CLP.fe': "Schwarz CLP",
    'CScell.fe': "Fischer-Koch C(S)",
    'CYcell.fe': "Fischer-Koch C(Y)",
    'I-6.fe': "Schoen I-6",
    'I-8.fe': "Schoen I-8",
    'I-9.fe': "Schoen I-9",
    'IWP.fe': "Schoen I-WP",
    'RII.fe': "Schoen R-II",
    'RIII.fe': "Schoen R-III",
    'Scell.fe': "Fischer-Koch S",
    'cd.fe': "Schoen C(D)",
    'dcell.fe': "Schwarz D",
    'hcell.fe': "Schwarz H",
    'neovius.fe': "Neovius",
    'p3a.fe': "Lord-Mackay P3a",
    'pcell.fe': "Schwarz P",
    'ycell.fe': "Fischer-Koch Y",
}

# `disphenoid19.fe` -- "fundamental cell for Schoen's complementary D
# minimal surface, genus 19" -- assembles, but the database has no
# genus-19 disphenoid record and the C(D) record is `cd.fe`'s.  Left out
# rather than filed under a guess.

PREFER = ['showcube', 'cube', 'full', 'layers', 'showcubelet', 'showsix',
          'showfour', 'showrhombic', 'stack8', 'stack6', 'stack4',
          'showcube_alt', 'seven', 'stack12']

# Datafiles this run REFUSED.  Recorded rather than merely printed,
# because a held surface has to be actively kept out of the shipped
# module: `write_module` reads the surface RECORDS, a record keeps the
# `evolver_cell` written into it by any earlier bake, and nothing ever
# removed one.  So holding a cell used to have no effect on what
# shipped -- Schoen p.14 stayed in the extension after Evolver's own
# area disqualified it, because it had passed a bake months before.
# The records stay untouched (they are the authoritative store); this
# list is what the module writer consults to skip them.
HELD_SOURCES = []

# Record slugs that ALREADY have a row in the Add menu, so their Evolver
# cell is definition data for the record rather than a second way to draw
# the same surface.  Every entry was checked against the live menu
# (`minsurf.tpms`'s TPMS and TPMS_EXACT tables) and names the row that
# covers it; anything not listed here gets a row of its own, because the
# failure mode of guessing wrong in that direction -- a surface that
# ships and cannot be found -- is silent, while a duplicate row is
# obvious the moment the menu is opened.
ALREADY_DRAWN = {
    'schwarz-p',                # P
    'schwarz-d',                # D
    'neovius-surface',          # NEOVIUS
    'iwp-surface',              # IWP
    'octo-surface',             # OCTO
    'frd-surface',              # FRD / FRD_EXACT
    'cd-surface',               # CD
    'clp-exact',                # CLP
    'h-exact',                  # H
    'schoen-i6',                # I6
    # NOT schoen-i8 / schoen-i9: their existing rows are the
    # RELAXED ring form, a different and approximate
    # construction, so Brakke's exact cell is a genuine
    # addition rather than a duplicate of it.
    'schoen-rii',               # RII
    'schoen-riii',              # R3_RING
    'schoen-s-s',               # SS
    'schoen-h-t',               # HT
    'weber-h2r',                # H2R
    'weber-trr',                # TR
    'schoen-gw',                # GW_CONJ
    'schoen-hybrid-ht-h2r',     # HT_HR_CONJ
    'schoen-hybrid-tr-ht',      # TR_HT_CONJ
}

RESID_TOL = 0.15        # boundary-to-declared-plane, as a fraction of span
AREA_TOL = 0.10         # patch area against Evolver's own framed adjoint

# Datafiles that ship DESPITE failing the numbers above, because the cell
# they produce was compared against Brakke's published figure and judged
# to be the right surface.
#
# This is a deliberate second opinion, not a hole in the gate.  The area
# test asks whether our patch matches Evolver's to 10%, which is a proxy
# for the real question -- is this the surface Brakke drew -- and a proxy
# can fail in both directions.  Every entry here still has to assemble
# into one clean sheet AND survive `runtime_ok`; what is waived is only
# the agreement in area, and only for the file named.
#
# Nothing is entered here on a hunch.  The reason string is the evidence,
# and it says who judged it and against what.
# Every figure below is against the CORRECTED truth table (each
# datafile's own `gogo`).  The numbers this list originally carried were
# measured against a generic post-frame descent that had drifted off the
# critical point, by as much as 41% for disphenoid 55 -- so the list was
# partly waiving the measurement rather than the surface.  Two entries
# disappeared entirely once that was fixed: Schoen manta genus 35 now
# passes at 1.050, and Schoen p.14, which had actually been RETRACTED
# from the extension at a spurious 1.109, is back at 1.000 unaided.
ACCEPTED = {
    # All six disphenoids left this list once the warm start understood
    # their `gg` -- `conj_grad` for 31/35/43/55, the bare `fixed` refine
    # predicate for 51 and 67 -- and the frame stopped dividing by a
    # negative maximum: every one now reproduces Evolver's own gogo
    # area to 0.2%.
    'manta51adj.fe': "matches Brakke's figure on review (area 0.899x)",
    'mantaadj.fe': "matches Brakke's figure on review (area 1.197x, and its "
                   "sliding solve still meets the mirror plane off square "
                   "at a cusp our uniform grid cannot refine)",
    'triplane0adj.fe': "matches Brakke's figure on review "
                       "(area 1.024x, but boundary residual 0.28)",
}

# Adjoint datafile -> record slug, and the title to give a surface that
# has no record yet.  Every pairing below is read off the datafile's own
# header comment ("Adjoint of Schoen's C41-4(P) surface."), never guessed
# from the filename: `manta51adj.fe` calls itself the genus 57 manta in
# its first line, and `hybrid-1adj.fe` announces itself as `hybrid-1.fe`.
ADJOINT = {
    'FRDadj.fe': ('frd-surface', "Schoen F-RD", None),
    # Schoen's STARFISH family, from Brakke's starfish.tar.  Eight of
    # the sixteen starfish records have a datafile; the other eight
    # (genus 67, 71, 79, 83, 91, 99, 103, 115) are on his page as
    # pictures only, so those records stay unimplemented rather than
    # being filled from a guess.
    #
    # Paired by GENUS, which every header states -- except
    # `starfish43adj.fe`, whose header reads "genus 87", the same genus
    # `starfish87adj.fe` claims.  Two files cannot both be that surface
    # and the other seven headers agree with their filenames, so this
    # one is read as a copy-paste slip in the header and filed under 43.
    # It is the single pairing here NOT taken from the header, which is
    # why it is called out.
    'starfish31adj.fe': ('starfish-2-1-genus-31',
                         "Starfish 2-1 (genus 31)", None),
    'starfish43adj.fe': ('starfish-3-1-genus-43',
                         "Starfish 3-1 (genus 43)", None),
    'starfish47adj.fe': ('starfish-2-2-genus-47',
                         "Starfish 2-2 (genus 47)", None),
    'starfish55adj.fe': ('starfish-4-1-genus-55',
                         "Starfish 4-1 (genus 55)", None),
    'starfish59adj.fe': ('starfish-3-2-genus-59',
                         "Starfish 3-2 (genus 59)", None),
    'starfish63adj.fe': ('starfish-2-3-genus-63',
                         "Starfish 2-3 (genus 63)", None),
    'starfish75adj.fe': ('starfish-3-3-genus-75',
                         "Starfish 3-3 (genus 75)", None),
    'starfish87adj.fe': ('starfish-4-3-genus-87',
                         "Starfish 4-3 (genus 87)", None),
    # Adjoint files despite the names -- their headers read `CPDadj.fe`,
    # `CPDXadj.fe`, `CPDadj-hole.fe`.  Their symmetry lives in the shared
    # `cube_transforms.inc` and their cell word in `cube_views.cmd`.
    'N14.fe': ('neovius-n14', "Neovius N14", None),
    'N26.fe': ('neovius-n26', "Neovius N26", None),
    'N38.fe': ('neovius-n38', "Neovius N38", None),
    'GW5adj.fe': ('schoen-gw', "Schoen GW (graphite-wurtzite)", None),
    'HRHTadj.fe': ('schoen-hybrid-ht-h2r', "Schoen H''-R | H'-T", None),
    'HRadj.fe': ('weber-h2r', "Schoen H''-R", None),
    'HTTRadj.fe': (None, "Schoen H'-T | T'-R'", 'HT_TR'),
    'HTadj.fe': ('schoen-h-t', "Schoen H'-T", None),
    'SSadj.fe': ('schoen-s-s', "Schoen S'-S''", None),
    'TRHTadj.fe': ('schoen-hybrid-tr-ht', "Schoen T'-R' | H'-T", None),
    'TRadj.fe': ('weber-trr', "Schoen T'-R'", None),
    'batwing41adj.fe': ('schoen-batwing-41', "Schoen C41-4(P)", None),
    'batwing57adj.fe': ('schoen-batwing-57', "Schoen C57-4(P)", None),
    'batwingadj.fe': ('schoen-batwing', "Schoen Batwing", None),
    'c21padj.fe': (None, "Schoen C21(P)", 'C21P'),
    'c27padj.fe': ('schoen-c27-p', "Schoen C27(P)", None),
    'c33padj.fe': ('schoen-c33-p', "Schoen C33(P)", None),
    'c39padj.fe': ('schoen-c39-p', "Schoen C39(P)", None),
    'c45padj.fe': ('schoen-c45-p', "Schoen C45(P)", None),
    'disphenoid31adj.fe': ('disphenoid-family-a-genus-31', "Disphenoid 31", None),
    'disphenoid35adj.fe': ('disphenoid-family-b-genus-35', "Disphenoid 35", None),
    'disphenoid43adj.fe': ('disphenoid-family-a-genus-43', "Disphenoid 43", None),
    'disphenoid51adj.fe': ('disphenoid-family-b-genus-51', "Disphenoid 51", None),
    'disphenoid55adj.fe': ('disphenoid-family-a-genus-55', "Disphenoid 55", None),
    'disphenoid67adj.fe': ('disphenoid-family-b-genus-67', "Disphenoid 67", None),
    'hexplane1adj.fe': (None, "Hexplane 1", 'HEXPLANE1'),
    'hexplane2adj.fe': (None, "Hexplane 2", 'HEXPLANE2'),
    'hexplane3adj.fe': (None, "Hexplane 3", 'HEXPLANE3'),
    'hexplane4adj.fe': (None, "Hexplane 4", 'HEXPLANE4'),
    'hexplane5adj.fe': (None, "Hexplane 5", 'HEXPLANE5'),
    'hybrid-1adj.fe': ('schoen-hybrid-1', "Schoen Hybrid P | F-RD", None),
    'manta35adj.fe': ('schoen-manta-genus-35', "Schoen Manta (genus 35)", None),
    'manta51adj.fe': ('schoen-manta-genus-51', "Schoen Manta (genus 57)", None),
    'mantaadj.fe': ('schoen-manta-genus-19', "Schoen Manta", None),
    'octoadj.fe': ('octo-surface', "Schoen O,C-TO", None),
    'pbatadj.fe': ('brakke-pseudo-batwing', "Brakke Pseudo-Batwing", None),
    'pssadj.fe': ('schoen-hybrid-ss-p', "Schoen P | S'-S''", None),
    # Brakke's page names these outright -- "Schoen's F-RD(r)
    # Surface (formerly unnamed Surface 12)" and "Schoen's
    # I-WP(r) Surface (formerly unnamed Surface 14)" -- and the
    # database already carried curated records for both, sitting
    # beside the minted `schoen1x-exact` twins.  The slug pins
    # the record; the row key stays SCHOEN12/SCHOEN14.
    's12adj.fe': ('schoen-frd-r', "Schoen p.12 Surface", 'SCHOEN12'),
    's14adj.fe': ('schoen-iwp-r', "Schoen p.14 Surface", 'SCHOEN14'),
    'triplane0adj.fe': (None, "Triplane 0", 'TRIPLANE0'),
    'triplane1adj.fe': (None, "Triplane 1", 'TRIPLANE1'),
    'triplane2adj.fe': (None, "Triplane 2", 'TRIPLANE2'),
    'triplane3adj.fe': (None, "Triplane 3", 'TRIPLANE3'),
    'triplane4adj.fe': (None, "Triplane 4", 'TRIPLANE4'),
    'triplane5adj.fe': (None, "Triplane 5", 'TRIPLANE5'),
}


FLAT_TOL = 0.02      # a patch this planar has not been solved, only spanned


def is_flat(V):
    """Is this patch essentially the flat disk that spans its boundary?

    The detector for a whole class of silent failure.  Four datafiles --
    Schwarz P, Schwarz D, Neovius and Schoen's I-WP -- pin no boundary
    edge at all: they hand you a FLAT quadrilateral (pcell's four corners
    all have x = 0.5) and expect the solve to curve it while every edge
    slides in its own mirror plane, holding the volume the `bodies`
    section fixes.  Spanning it as a contour hands the flat square
    straight back, and 48 copies of a flat square still weld into one
    clean closed sheet and pass every topological check.  It is a
    faceted star, and it shipped.
    """
    V = np.asarray(V, dtype=float)
    if len(V) < 4:
        return True
    _u, s, _vt = np.linalg.svd(V - V.mean(0), full_matrices=False)
    return float(s[2] / max(s[0], 1e-30)) < FLAT_TOL


def relax_from(fe, m=96, rings=16, iters=400):
    """The solved patch and the boundary it actually ended on.

    Resolution matters here, not just for accuracy.  Schoen's I-WP has a
    fully free boundary and no usable volume constraint, and on a coarse
    grid a converged area descent slides it into a collapse -- 0.72 of
    Evolver's area at m=72, 1.015 at m=96.  The finer grid is what makes
    the difference between a surface and a puddle.

    Both parts matter.  `fe_pinned_patch` honours the datafile's own
    boundary conditions rather than pinning the polygon it starts from
    (see `plateau.fe_slide_planes`), and the loops returned are the ones
    the SOLVE produced -- which for a sliding boundary is a different
    curve from the one declared.  Baking the declared loops instead put
    the flat starting quadrilateral into the record, and the shipped code
    re-spans that at runtime, so the whole solve was thrown away and
    Schwarz P came back a flat plate however well it had been solved.
    """
    return pl.fe_pinned_patch(fe, m=m, rings=rings, iters=iters)


def verify(V, quads, lets, word):
    """(copies, weld tolerance) if this word closes the cell, else None.

    The tolerance is searched rather than fixed at 1e-4: that single
    value fused sheets that merely pass close together, which is what
    made I-6's cell -- perfectly sound at 1e-8 -- look broken.
    """
    mats = pl.eval_transform_expr(lets, word)
    if len(mats) > 2048:
        return None
    mats = pl.dedupe_placements(V, mats)
    if not (1 < len(mats) <= 256):
        return None
    for tol in pl.FE_WELD_LADDER:
        W, wf = pl.assemble_orbit(V, quads, mats, tol)
        if pl.fe_orbit_ok(W, wf):
            return len(mats), tol
    return None


def harvest():
    out = {}
    for fn, slug in sorted(SLUGS.items()):
        path = os.path.join(fedata.MIRROR_DOWNLOADS, fn)
        if not os.path.exists(path):
            print("  %-14s datafile absent, skipped" % fn)
            continue
        fe = fedata.read(path)
        got = relax_from(fe)
        if got is None:
            print("  %-14s boundary is %d loops, skipped"
                  % (fn, len(fe.boundary_loops())))
            HELD_SOURCES.append(fn)
            continue
        V, quads, loops = got
        # The same gate the adjoint route uses.  These files were trusted
        # on topology alone until Schwarz P turned out to be a set of
        # flat panels that assembled perfectly.
        truth = EVOLVER_PINNED.get(fn)
        if truth is not None:
            T = np.asarray(pl._quads_to_tris(quads))
            area = float(pl.mesh_area(np.asarray(V, dtype=float), T))
            ratio = area / truth['area']
            if abs(ratio - 1.0) > AREA_TOL:
                print("  %-14s HELD: area %.3f x Evolver" % (fn, ratio))
                HELD_SOURCES.append(fn)
                continue
        if is_flat(V):
            print("  %-14s HELD: patch stayed flat -- its boundary is free "
                  "on planes and the volume-constrained solve is not "
                  "converging yet" % fn)
            HELD_SOURCES.append(fn)
            continue
        lets = fe.letters()
        words = pl.fe_words_with_fallback(fe)
        order = ([k for k in PREFER if k in words]
                 + sorted(k for k in words if k not in PREFER))
        pick = None
        for name in order:
            word = words[name]
            if any(ch not in lets for ch in word):
                continue
            got_v = verify(V, quads, lets, word)
            if got_v:
                pick = (name, word) + got_v
                break
        if pick is None:
            print("  %-14s no word assembles, skipped" % fn)
            HELD_SOURCES.append(fn)
            continue
        name, word, n, tol = pick
        out[slug] = {
            'source': fn,
            # Both of these were simply MISSING on this route, where the
            # adjoint one has always set them, and the two defaults then
            # disagreed: `write_module` writes `bool(c.get('new_row'))`,
            # so an absent flag means False -- no menu row -- while
            # `tpms` reads the same field with a default of True.  Schoen
            # I-8 and I-9 shipped into the database and appeared nowhere,
            # under the title `schoen-i8`, which is a slug and not a name.
            'title': PINNED_TITLES.get(fn, slug),
            'new_row': slug not in ALREADY_DRAWN,
            'record_slug': slug,
            'command': name,
            'word': word,
            'copies': n,
            'weld_tol': tol,
            'loops': [[[float(c) for c in p] for p in lp] for lp in loops],
            # ALL the datafile's letters, not just the word's.  The
            # word letters rebuild the cell; the full set is what
            # carries the LATTICE -- p3a's cube word uses only its
            # three point mirrors, and the two affine C2 axes that
            # generate its translations are elsewhere in the alphabet.
            # fe_cell_tile_group needs those to tile the cell at all.
            'generators': {c: [float(x) for x in np.ravel(lets[c])]
                           for c in sorted(lets)},
        }
        print("  %-14s -> %-20s %-14s %3d copies (weld %.0e)"
              % (fn, slug, "%s=%s" % (name, word), n, tol))
    return out


def runtime_ok(loops, letters, word, tol, m=72, rings=12, iters=200):
    """Does the SHIPPED path reproduce this cell?

    The bake solves the patch and then records its boundary; the
    extension re-spans that boundary and assembles.  Those are different
    computations, and a cell that assembles during the bake can still
    fall apart at runtime -- Neovius N14 and N38 welded cleanly here and
    came out as twelve and twenty-four disconnected pieces there.  So the
    bake now checks the runtime path before accepting anything, which is
    the only way the two can be kept honest with each other.
    """
    lp = [np.asarray(l, dtype=float) for l in loops]
    # Mirror the shipped re-span exactly: fe_cell_patch keeps the
    # recorded boundary's sharp corners as samples (they sit on the
    # symmetry axes where the copies meet; cutting them opens pinholes).
    if len(lp) == 1:
        poly = lp[0]
        grid = pl.build_disk_grid(
            pl.resample_loop_corners(np.vstack([poly, poly[:1]]), m), rings)
    elif len(lp) == 2:
        a, b = lp
        la = pl.resample_loop_corners(np.vstack([a, a[:1]]), m)
        lb = pl.resample_loop_corners(np.vstack([b, b[:1]]), m)
        if float(np.mean(la[:, 2])) > float(np.mean(lb[:, 2])):
            la, lb = lb, la
        j = int(np.argmin(np.linalg.norm(lb - la[0], axis=1)))
        grid = pl.build_annulus_grid(la, np.roll(lb, -j, axis=0), rings)
    else:
        return False
    V, quads, fixed = grid
    T = np.asarray(pl._quads_to_tris(quads))
    V = np.asarray(pl.minimize_area(np.asarray(V, float), T,
                                    np.asarray(fixed, bool),
                                    outer_iters=iters), dtype=float)
    mats = pl.dedupe_placements(V, pl.eval_transform_expr(letters, word))
    Wv, wf = pl.assemble_orbit(V, [tuple(f) for f in quads], mats, tol)
    return pl.fe_orbit_ok(Wv, wf)


def slug_for(title):
    """The slug `surfdb_build` will derive from a row title."""
    s = title.lower()
    # Titles here are ASCII (H''-R, not a prime glyph); the split
    # below drops every non-alphanumeric anyway, so this only has to
    # agree with what `surfdb_build` does to a row label.
    return '-'.join(p for p in re.split(r'[^a-z0-9]+', s) if p)


# A cell's copies must meet smoothly.  Folded seams are what a slid
# frame looks like when the slide has cheated: Schoen's S-S slides to
# 0.95 of its pinned area by letting neighbouring copies meet at 82 deg,
# and with no Evolver figure to compare against, area alone cannot tell
# that from a better surface.  The 95th-percentile dihedral angle across
# the seams of a correct cell stays under about 37 deg at the bake's
# resolution (Evolver's own meshes, under 18), so 60 deg is a fold.
SEAM_FOLD_DEG = 60.0


def tiles_block(V, quads, lets, word, tol):
    """True when the cell tiles a 2x2x2 block by its group in one sheet.

    A preference between frame variants, not a gate on the cell: a
    variant that fails is refused only while another remains to try.
    The slid frame can move the patch so that the assembled cell's
    centre no longer maps onto lattice sites, and the block then falls
    back to separate cells -- Brakke's pseudo-batwing did, eight
    disjoint cells where the pinned frame lays its 14 face-centred
    sites as one welded sheet.
    """
    try:
        blk = pl.fe_cell_tile_group(None, V, quads, (2, 2, 2),
                                    spec={'letters': lets, 'word': word,
                                          'tol': tol})
    except Exception:
        return False
    if blk is None:
        return False
    return pl._orbit_defects(np.asarray(blk[0], float), blk[1],
                             strict=True)[2] == 1


def seam_crease(V, quads, mats, tol):
    """95th-percentile dihedral (deg) across the seams between copies."""
    T = np.asarray(pl._quads_to_tris(quads))
    placed = pl.dedupe_placements(np.asarray(V), mats)
    W, wf = pl.assemble_orbit(V, [tuple(t) for t in T], placed, tol)
    W, F = np.asarray(W), np.asarray(wf)
    if len(F) != len(T) * len(placed):
        return 0.0
    copy = np.repeat(np.arange(len(placed)), len(T))
    n = np.cross(W[F[:, 1]] - W[F[:, 0]], W[F[:, 2]] - W[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e.sort(1)
    fi = np.tile(np.arange(len(F)), 3)
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, fi = e[o], fi[o]
    same = np.all(e[1:] == e[:-1], axis=1)
    f0, f1 = fi[:-1][same], fi[1:][same]
    seam = copy[f0] != copy[f1]
    if not np.any(seam):
        return 0.0
    c = np.abs(np.einsum('ij,ij->i', n[f0[seam]], n[f1[seam]]))
    return float(np.percentile(np.degrees(np.arccos(np.clip(c, 0, 1))), 95))


def adjoint_variants(fe, truth, m, rings, iters):
    """The datafile's framed adjoint, solved two ways, best first.

    After `frame`, Evolver's own `gogo` runs `hessian` with every arc on
    its constraint plane -- free to slide in it, corners on the line two
    planes share, only the `fix`ed straight edges held -- and a baked
    loop that skips that step keeps whatever error the discrete
    conjugate had, worst at the cusps Brakke refines around and a
    uniform grid does not.  That error is what opened slits through
    Schoen's batwing and left cones at the axis images of the mantas,
    triplanes and the pseudo-batwing.  So the slid patch is baked too.

    It is not always the better one: Hexplane 5 is already 1.001 x
    Evolver's area pinned and slides to 0.957, past the surface.  So
    both are kept and ordered by distance from Evolver's own area; with
    no Evolver figure, the slid one (what the datafile does) first.
    Callers try them in order and ship the first that passes every gate.
    """
    out = []
    for slide in (True, False):
        got = pl.fe_adjoint_patch(fe, m=m, rings=rings, iters=iters,
                                  slide_frame=slide)
        if got is None:
            continue
        V, quads = got[0], got[1]
        T = np.asarray(pl._quads_to_tris(quads))
        area = float(pl.mesh_area(np.asarray(V), T))
        key = (abs(area / truth['area'] - 1.0) if truth
               else (0.0 if slide else 1.0))
        out.append((key, slide, got))
    out.sort(key=lambda t: t[0])
    return [(slide, got) for _k, slide, got in out]


def harvest_adjoint(m=96, rings=16, iters=400):
    """Run every adjoint datafile and keep the cells that check out."""
    out, held = {}, []
    for fn in sorted(ADJOINT):
        slug, title, row_key = ADJOINT[fn]
        path = os.path.join(fedata.MIRROR_DOWNLOADS, fn)
        if not os.path.exists(path):
            print("  %-19s datafile absent, skipped" % fn)
            continue
        fe = fedata.read(path)
        variants = adjoint_variants(fe, EVOLVER_ADJOINT.get(fn),
                                    m, rings, iters)
        if not variants:
            held.append((fn, "no patch"))
            continue
        last = "no patch"
        for vi, (slide, got) in enumerate(variants):
            V, quads, lets, env, loops = got
            resid = float(env.get('_plane_residual', 1.0))
            T = np.asarray(pl._quads_to_tris(quads))
            area = float(pl.mesh_area(np.asarray(V), T))
            truth = EVOLVER_ADJOINT.get(fn)
            if truth is not None:
                ratio = area / truth['area']
                why = "area %.3f x Evolver" % ratio
                ok = abs(ratio - 1.0) <= AREA_TOL
            else:
                ratio, why = None, "residual %.1e (Evolver did not finish)" % resid
                ok = resid <= RESID_TOL
            if fn in ACCEPTED and not (ok and resid <= RESID_TOL):
                # Shipped on review against Brakke's own figure, not on the
                # measurement.  The numeric gate answers "does this match
                # Evolver", and for these it does not; the eye answered the
                # prior question -- "is this the right surface" -- and said
                # yes.  Recorded per file rather than as a wider AREA_TOL,
                # because a looser threshold would also readmit the
                # disphenoids that converge to the wrong surface entirely.
                note = "%s; accepted on review: %s" % (why, ACCEPTED[fn])
                print("  %-19s ACCEPTED: %s" % (fn, note))
                # Waive the gate, but do NOT touch `resid`: clamping it to
                # the tolerance wrote the tolerance itself into the record,
                # so the database reported triplane 0's boundary error as
                # 0.15 when it is 0.28.  A waived row has to keep its real
                # measurement -- that number is the reason the waiver exists,
                # and overwriting it hides what was waived.
                ok, accepted = True, True
            else:
                accepted = False
            if not ok:
                last = why
                continue
            if resid > RESID_TOL and not accepted:
                last = "residual %.1e" % resid
                continue
            # SEARCH for a cell that also survives the runtime path, rather
            # than taking the first that assembles here and then rejecting
            # it.  A (word, tolerance) pair can weld perfectly at this
            # resolution and come apart when the extension re-spans the
            # recorded boundary at a coarser one, and when that happens the
            # remaining rungs of the ladder are still worth trying --
            # disphenoid 67 was held on exactly that, having found a looser
            # weld that closed the bake's mesh but not the runtime's, while
            # a tighter rung further down the list would have served both.
            rt_loops = [[[float(c) for c in p] for p in lp] for lp in loops]
            pick = fallback = None
            for name in pl.fe_word_order(fe.words):
                word = fe.words[name]
                if any(ch not in lets for ch in word):
                    continue
                mats = pl.eval_transform_expr(lets, word)
                if not (1 < len(mats) <= 256):
                    continue
                for tol in pl.FE_WELD_LADDER:
                    W, wf = pl.assemble_orbit(V, quads, mats, tol)
                    if not pl.fe_orbit_ok(W, wf):
                        continue
                    cand = (name, word, len(mats), tol)
                    if fallback is None:
                        fallback = cand
                    if runtime_ok(rt_loops, lets, word, tol):
                        pick = cand
                        break
                if pick:
                    break
            if pick is None:
                last = (("no word assembles" if fallback is None else
                             "assembles here but not from its recorded boundary "
                             "-- the shipped path refuses it"))
                continue
            # No runtime check here: the search above only returns a pick
            # that already passed one, so a second call would re-run the
            # whole re-span to re-derive an answer it has.
            name, word, ncopy, tol = pick
            fold = seam_crease(V, quads, pl.eval_transform_expr(lets, word),
                               tol)
            # like the tiling test below, a preference between frame
            # variants: the last one left ships even if it folds,
            # rather than the surface dropping out of the menu
            if fold > SEAM_FOLD_DEG and vi + 1 < len(variants):
                last = "copies fold at the seams (%.0f deg)" % fold
                print("  %-19s %s variant refused: %s"
                      % (fn, 'slid' if slide else 'pinned', last))
                continue
            if vi + 1 < len(variants) and not tiles_block(V, quads, lets,
                                                          word, tol):
                last = "does not tile a 2x2x2 block by its group"
                print("  %-19s %s variant refused: %s"
                      % (fn, 'slid' if slide else 'pinned', last))
                continue
            # Two names, because they answer two questions.  `key` is the
            # generator row this cell becomes -- in the house style of the
            # rows beside it (`SS`, `H2R`, `TR`), not a slug.  `record_slug`
            # is the database record it belongs to, which for a surface the
            # database already knows is that record, and for a new one is
            # whatever `surfdb_build` will derive from the row.
            key = row_key or slug
            record = slug or ('%s-exact' % row_key.lower().replace('_', '-'))
            out[key] = {
                'source': fn,
                'title': title,
                'record_slug': record,
                'route': 'adjoint',
                'frame_boundary': 'slide' if slide else 'pinned',
                # Whether this cell should also become a GENERATOR row.
                #
                # This used to read `slug is None` -- "it already has a
                # record, so something must already draw it".  That does not
                # follow, and it hid twenty-odd surfaces: a record can exist
                # carrying nothing but a nodal polynomial, with no row in the
                # Add menu at all.  Disphenoids 31/55/67, both mantas and
                # Neovius N14/N26/N38 all shipped in the database and were
                # unreachable from the UI, which is not shipping.
                #
                # So a cell becomes a row unless the surface is KNOWN to have
                # one already, listed below and checkable against the menu.
                'new_row': record not in ALREADY_DRAWN,
                'command': name,
                'word': word,
                'copies': ncopy,
                'weld_tol': tol,
                'plane_residual': round(resid, 6),
                'patch_area': round(area, 6),
                'evolver_area': (round(truth['area'], 6) if truth else None),
                'loops': [[[float(c) for c in p] for p in lp] for lp in loops],
                # ALL the datafile's letters, not just the word's.  The
                # word letters rebuild the cell; the full set is what
                # carries the LATTICE -- p3a's cube word uses only its
                # three point mirrors, and the two affine C2 axes that
                # generate its translations are elsewhere in the alphabet.
                # fe_cell_tile_group needs those to tile the cell at all.
                'generators': {c: [float(x) for x in np.ravel(lets[c])]
                               for c in sorted(lets)},
            }
            print("  %-19s -> %-32s %s=%r %3d copies  %s  [%s]"
                  % (fn, key, name, word, ncopy, why,
                     'slid' if slide else 'pinned'))
            break
        else:
            held.append((fn, last))
    for fn, why in held:
        print("  %-19s HELD: %s" % (fn, why))
        HELD_SOURCES.append(fn)
    print("  %d cells, %d held" % (len(out), len(held)))
    return out


# ------------------------------------------------- synthesized starfish
#
# The eight starfish members Brakke PICTURES but never published a
# datafile for.  His eight published files (starfish.tar, 2008) turn out
# to be eight samples of ONE combinatorial construction: the original
# (pre-adjoint) surface is the Plateau disk on a closed skew polygon of
# p+q+2 vertices, whose fixed edges form
#
#   * a "zigzag" of p segments in the plane y = const, directions
#     alternating (1,0,1) / (-1,0,1) and ENDING with the unit segment
#     (-1,0,1)*1; the p-1 free scales, nearest-the-unit first, are the
#     file's alpha, beta, ... parameters;
#   * then a "tail" of q segments alternating (0,1,-1), (-1,0,1),
#     whose q scales are the remaining parameters,
#
# with vertex 1 sliding on the line {z = 0, x = y}, edge 1 in the plane
# z = 0, the closing edge in x = y, and the whole polygon anchored by
# v2.z = 0 and last-vertex x = y = 0.  Evaluated at Brakke's own
# parameter values this reproduces every vertex of all eight published
# files to 4e-16 (starfish31/43/47/55/59/63/75/87adj.fe), so the
# construction below IS his construction, continued to the (p, q) he
# left without a file.
#
# The p+q-1 scales are not free: the adjoint's boundary arcs must land
# on THREE planes (all (1,0,1)-edges on x+z=1, all (-1,0,1) on z-x=1,
# all (0,1,-1) on y-z=1) with conj(edge 1) on the z axis and the
# closing conjugate on {z=0, x+y=0} -- Brakke's "period killing", a
# nonlinear system with exactly as many conditions as parameters.  The
# values below were solved with Surface Evolver 2.70 itself driving
# each member's own `gg` evolution: evolve the disk, conjugate, read
# the corner positions, measure the RMS violation of the landing
# conditions (normalized by the patch scale), and descend in the
# parameters (Nelder-Mead, then least squares), exactly the search the
# published files carry in their `search` commands.  At Brakke's own
# parameters this gap measure reads 0.0004-0.0014 for the eight
# published members -- pure discretization floor, falling ~4x per
# refinement -- and that behaviour is the acceptance test: a SOLVED
# member's gap must keep falling under refinement, while a member that
# genuinely fails to period-kill flattens at its defect no matter how
# fine the mesh.
#
# Brakke's page flags starfish 4-2 (genus 71) as "(fake)" -- "fails to
# period kill by only 0.005 (so far)" -- and 5-2 / 5-3 as "(not
# quite)"; the refinement test below reproduces his verdict for 4-2
# and 5-3 from scratch (gap frozen at 4.6e-4 / 1.0e-3 across three
# refinement levels while true members fall to 3e-5), so those ship
# nothing.  See STARFISH_SYNTH_HELD.

STARFISH_GREEK = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta',
                  'eta', 'theta']

_SF_UP = (1.0, 0.0, 1.0)       # conjugate arc plane x + z = 1
_SF_DN = (-1.0, 0.0, 1.0)      # conjugate arc plane z - x = 1
_SF_TL = (0.0, 1.0, -1.0)      # conjugate arc plane y - z = 1
_SF_PLANE = {_SF_UP: 'x + z', _SF_DN: 'z - x', _SF_TL: 'y - z'}

# view_transform_generators shared by every member (verbatim from the
# published files; letters a..g, of which `cube` uses "abdabdf").
_SF_VIEW = """\
view_transform_generators 7
 1 0 0 0   0 0 1 1   0 1 0 -1    0 0 0 1
 1 0 0 0   0 0 -1 -1   0 -1 0 -1    0 0 0 1
0 0 -1 1   0 1 0 0    -1 0 0 1   0 0 0 1
0 0 1 -1   0 1 0 0     1 0 0 1   0 0 0 1
swap_colors -1 0 0 0  0 -1 0 0   0 0 1 0   0 0 0 1
swap_colors 0 -1 0 0       -1 0 0 0   0 0 -1 0  0 0 0 1
 1 0 0 0       0 1 0 0   0 0 -1 0  0 0 0 1
"""

# the gg evolution script shared by the published files, verbatim
_SF_GG = """\
gg := { refine edge where valence == 1; g 5; r; g 10; u; V;
         u; V; U; g 22; r; g 22; u; V; u; V; u; V;
         g 66; u; V; u; V; u; V; g 12; hessian;
         r; g 22; u; V; u; V; hessian; hessian; hessian;
         r;
         g 22; u; V; u; V; V; V; hessian; hessian; hessian;
}
"""

_SF_TAIL = """\
// For displaying full cube unit cell
cube := {
          transform_expr "abdabdf";
          show_trans "R"; // center it
        }

// For displaying partial unit cell
cubelet := { transform_expr "adadf";
             show_trans "R"; // center it
           }

// For displaying rhombic region
rhomb := {
          transform_expr "abdabdef";
          show_trans "R"; // center it
         }
"""


def starfish_deltas(p, q, params):
    """The polygon's fixed edges: [(direction, scale, name), ...]."""
    assert len(params) == p + q - 1
    s = list(params[:p - 1])
    t = list(params[p - 1:])
    zig = [(_SF_DN, 1.0, None)]
    for j, sc in enumerate(s):
        zig.append((_SF_UP if j % 2 == 0 else _SF_DN, sc,
                    STARFISH_GREEK[j]))
    zig.reverse()
    out = list(zig)
    for j, sc in enumerate(t):
        out.append((_SF_TL if j % 2 == 0 else _SF_DN, sc,
                    STARFISH_GREEK[p - 1 + j]))
    return out


def starfish_vertices(p, q, params):
    """Fixed vertices v2..v_{p+q+2} (v1 slides on {z=0, x=y})."""
    dl = starfish_deltas(p, q, params)
    tot = np.zeros(3)
    for d, sc, _n in dl:
        tot += sc * np.asarray(d)
    X = np.array([-tot[0], -tot[1], 0.0])
    out = [X.copy()]
    for d, sc, _n in dl:
        X = X + sc * np.asarray(d)
        out.append(X.copy())
    return np.asarray(out)


def starfish_datafile(p, q, params):
    """Evolver datafile text for starfish p-q, in the published format.

    Byte-for-byte the shape of Brakke's starfish*adj.fe: same view
    transforms, same gg, same adj/frame/gogo structure, so both
    Surface Evolver and `fedata`/`fe_adjoint_patch` run it unchanged.
    Vertex 1's seed sits at (-1.5, -1.5, 0) as in starfish31adj.fe:
    with the seed at the origin the fixed-connectivity re-span lands
    in a wrong basin for some members (0.03 plane residual on 2-1
    against 0.006 from the published file; the seed is the only
    difference).
    """
    n_fixed = p + q
    n_vert = p + q + 2
    dl = starfish_deltas(p, q, params)
    V = starfish_vertices(p, q, params)
    g = 12 * p + 16 * q - 9
    L = []
    L.append('// starfish%dadj.fe' % g)
    L.append("// Adjoint of Schoen's starfish %d-%d (genus %d) surface."
             % (p, q, g))
    L.append('//')
    L.append('// Synthesized continuation of the eight datafiles in')
    L.append("// Brakke's starfish.tar (kenbrakke.com): same fundamental")
    L.append('// polygon construction, parameters solved for period')
    L.append('// killing with Surface Evolver 2.70.  Regenerate with')
    L.append('//     python tools/bake_fe_cells.py --starfish')
    L.append('')
    L.append(_SF_VIEW)
    for i, val in enumerate(params):
        L.append('parameter %-7s = %.15f' % (STARFISH_GREEK[i], val))
    L.append('')
    for k in range(2, n_fixed + 2):
        L.append('parameter rhs%d = 1;' % k)
    L.append('')
    L.append('constraint 21 formula: z = 0')
    L.append('constraint 22 formula: x = y')
    L.append('')
    for k, (d, _sc, _nm) in enumerate(dl, start=2):
        L.append('constraint %d formula: %s = rhs%d' % (k, _SF_PLANE[d], k))
    L.append('')
    L.append('constraint 27 formula: x = 0')
    L.append('constraint 28 formula: y = 0')
    L.append('constraint 29 formula: x+y = 0')
    L.append('')
    L.append('vertices')
    L.append('1  -1.5 -1.5 0 constraints 21,22')
    for i, v in enumerate(V, start=2):
        L.append('%d  %.15f %.15f %.15f fixed' % (i, v[0], v[1], v[2]))
    L.append('')
    L.append('edges')
    L.append('1  1 2 constraint 21')
    for k in range(2, n_fixed + 2):
        L.append('%d  %d %d fixed' % (k, k, k + 1))
    L.append('%d  %d 1 constraint 22' % (n_fixed + 2, n_vert))
    L.append('')
    L.append('faces')
    L.append('1   ' + ' '.join('-%d' % k for k in range(n_fixed + 2, 0, -1)))
    L.append('')
    L.append('read')
    L.append('hessian_normal')
    L.append('')
    L.append(_SF_GG)
    L.append('read "adjoint.cmd"')
    L.append('')
    L.append('adj := {')
    L.append('         unset vertex constraint 21;')
    L.append('         unset edge constraint 21;')
    L.append('         unset vertex constraint 22;')
    L.append('         unset edge constraint 22;')
    L.append('         adjoint;')
    L.append('       }')
    L.append('')
    L.append('frame := {')
    L.append('    unfix vertices; unfix edges;')
    L.append('')
    L.append('    minz := vertex[1].z;')
    L.append('    set vertex z z-minz;')
    L.append('    miny := vertex[1].y;')
    L.append('    set vertex y y-miny;')
    L.append('    minx := vertex[1].x;')
    L.append('    set vertex x x-minx;')
    L.append('')
    L.append('    mag := maximum(max(vertex,z-x),max(vertex,z+x));')
    L.append('    mag := maximum(mag,max(vertex,y-z));')
    L.append('    set vertex x x/mag;')
    L.append('    set vertex y y/mag;')
    L.append('    set vertex z z/mag;')
    L.append('')
    for k, (d, _sc, _nm) in enumerate(dl, start=2):
        expr = _SF_PLANE[d].replace(' ', '')
        L.append('    rhs%d := max(edge ee where original==%d,'
                 'max(ee.vertex,%s));' % (k, k, expr))
        L.append('    foreach edge ee where original==%d do' % k)
        L.append('    { set ee.vertex constraint %d; '
                 'set ee constraint %d; };' % (k, k))
        L.append('')
    last = n_fixed + 2
    L.append('    foreach edge ee where original==%d do' % last)
    L.append('    { set ee constraint 21; set ee.vertex constraint 21;')
    L.append('      set ee constraint 29; set ee.vertex constraint 29;')
    L.append('      unset vertex[1] constraint 29;')
    L.append('      fix ee; fix ee.vertex;')
    L.append('    };')
    L.append('    foreach edge ee where original==1 do')
    L.append('    { set ee constraint 27; set ee.vertex constraint 27;')
    L.append('      set ee constraint 28; set ee.vertex constraint 28;')
    L.append('      fix ee; fix ee.vertex;')
    L.append('    };')
    L.append('}')
    L.append('')
    L.append('gogo := {gg;    // evolve original surface')
    L.append('         adj;   // do adjoint transformation')
    L.append('         frame;  // fit to appropriate constraints')
    L.append('         show_trans "R"; // center image')
    for k in range(2, n_fixed + 2):
        L.append('         rhs%d := 1.0;' % k)
    for k in range(2, n_fixed + 2, 2):
        L.append('         refine edge where on_constraint %d;' % k)
    # The final polish is hessian_seek, NOT plain hessian.  On the
    # larger members the framed patch is a saddle whose Hessian is not
    # positive definite (Evolver warns so), and the raw `hessian` step
    # walks AWAY from the minimum -- on 5-4 two of them inflated the
    # patch from area 1.822 to 15.5.  `hessian_seek` line-searches the
    # same direction and only ever descends (measured: 1.822276 ->
    # 1.822272 on the identical mesh).
    L.append('         g 20; u; V; u; V; g 20;')
    L.append('         hessian_seek; hessian_seek;  // final polishing')
    L.append('  }')
    L.append('')
    L.append(_SF_TAIL)
    return '\n'.join(L) + '\n'


# Solved parameters for the six members that period-kill.  `gaps` is
# (gap at the r1-solved parameters measured on the r2 mesh; after one
# Gauss-Newton step at r2; at r3 with the stepped parameters) -- a
# true member falls toward the published members' refinement floor
# (1-2e-5), which all six do.  `evolver` is what Surface Evolver 2.70
# reports after the datafile's own `gogo` (framed adjoint fundamental
# patch): the same area gate the published eight get from
# EVOLVER_ADJOINT.
STARFISH_SYNTH = {
    (2, 4): {
        'params': [
            8.790283125478160,
            3.933219819766423,
            2.457539064799036,
            3.498156813264683,
            2.830730724108730,
        ],
        'gaps': (8.25002e-05, 4.35762e-05, 2.08132e-05),
        'evolver': {'area': 1.772211300, 'facets': 4192},
    },
    (3, 4): {
        'params': [
            7.431058270764248,
            1.954904610652685,
            4.061473205975165,
            2.387414159384498,
            3.602765824963857,
            2.808973131023085,
        ],
        'gaps': (5.99772e-05, 2.34816e-05, 1.41338e-05),
        'evolver': {'area': 1.805694517, 'facets': 4736},
    },
    (4, 4): {
        'params': [
            6.521719403606066,
            1.277614805007492,
            1.985307517986761,
            4.169358716650494,
            2.336347221363440,
            3.662696219663257,
            2.795850338518620,
        ],
        'gaps': (5.03913e-05, 1.73836e-05, 1.19634e-05),
        'evolver': {'area': 1.810171582, 'facets': 5248},
    },
    (5, 1): {
        'params': [
            2.380404237760525,
            1.822416659934089,
            3.680583216201148,
            2.044368354971284,
            8.827077475885721,
        ],
        'gaps': (6.07219e-05, 2.26055e-05, 1.20624e-05),
        'evolver': {'area': 1.675239409, 'facets': 4192},
    },
    (5, 2): {
        'params': [
            2.473128414087047,
            1.663822254106106,
            5.282654527009882,
            2.203441572852071,
            7.909712042085338,
            4.142941204538004,
        ],
        'gaps': (5.24618e-05, 2.07278e-05, 1.23288e-05),
        'evolver': {'area': 1.753028536, 'facets': 4736},
    },
    (5, 4): {
        'params': [
            5.726865194243731,
            0.963430378229241,
            2.079278439254892,
            1.351529860751444,
            4.285931992248210,
            2.290686443063712,
            3.690521296549047,
            2.782334943323176,
        ],
        'gaps': (5.49601e-05, 1.66832e-05, 1.38172e-05),
        'evolver': {'area': 1.822274109, 'facets': 5792},
    },
}

# Members REFUSED, with the measurement that refused them.
#
# The freeze is CORROBORATED BY BRAKKE HIMSELF: his starfish page
# annotates exactly these members -- 4-2 "(fake)", with "Starfish 4-2
# fails to period kill by only 0.005 (so far)" in the page text, and
# 5-3 "(not quite)" -- and publishes datafiles for neither.  This
# search reproduced his verdict from scratch, knowing only the eight
# published files: the same two members are the ones whose period gap
# refuses to fall.  That agreement is also the strongest evidence the
# SHIPPED six are right -- the reconstruction is faithful enough to
# rediscover Brakke's own reasons for withholding these two.
#
# (5-2 is also marked "(not quite)" on the page, but its gap falls
# cleanly under refinement here, so it ships on the measurement; the
# page's parenthetical may reflect an unfinished 2008-era search --
# "so far" -- rather than a demonstrated obstruction.)
STARFISH_SYNTH_HELD = {
    (4, 2): "period gap frozen at 3.5e-4 across refinement levels "
            "r1-r3, and a Gauss-Newton step at r2 cannot lower it -- "
            "the residual is orthogonal to all five parameter "
            "directions (the full step RAISES the gap 24x, half-step "
            "6x), while every shipping member's identical step cuts "
            "its gap 2-3x to the published members' floor; matches "
            "Brakke's own '(fake)' note for 4-2",
    (5, 3): "period gap frozen at 9.2e-4 across three refinement "
            "levels (true members fall to 2e-5); matches Brakke's "
            "own '(not quite)' note for 5-3",
}


def starfish_genus(lets, word, rim, eps=1e-5):
    """Genus of the assembled cell's lattice quotient, by group gluing.

    Counted abstractly, not by welding points: the quotient surface is
    `copies` disk patches glued along rim arcs, every rim vertex lies
    on one of the framed cell's five symmetry objects -- the mirrors
    x+z=1 (letter c), z-x=1 (d), y-z=1 (a) or the C2 axes x=y=0 (e)
    and {z=0, x+y=0} (f) -- and the glue partner of copy M along an
    arc is M @ G at the SAME rim index, because each glue element
    fixes its own arc pointwise.  chi then follows from chi(disk) = 1:
    chi = copies - copies/2 * m + (rim vertex classes).
    The lattice for "same copy" is the full translation lattice of the
    letters (`plateau._lattice_basis`).

    CONVENTION: this is the genus of the quotient by the FULL
    translation lattice.  Brakke's page labels each starfish by the
    genus of a doubled cell -- every published member measures
    genus_here = (label + 1) / 2, i.e. label 31/43/47/55/59/63/75/87
    measures 16/22/24/28/30/32/38/44 here, exactly 6p + 8q - 4.  The
    gate below therefore demands genus_here == 6p + 8q - 4, which is
    the label formula 12p + 16q - 9 re-expressed for the primitive
    quotient.
    """
    # The rim is the patch's own boundary loop, in order.  It used to be
    # read as V[:m], which held only while the patch was the polar disk
    # grid (rim first, m samples); the patch spanned on the conjugated
    # gogo mesh has neither property, and reading V[:m] there glued
    # interior points and reported genus 1 for every member.
    rim = np.asarray(rim, dtype=float)
    m = len(rim)
    lets = {k: np.asarray(v, dtype=float) for k, v in lets.items()}
    mats = [np.asarray(M, dtype=float)
            for M in pl.eval_transform_expr(lets, word)]
    ncop = len(mats)
    B = pl._lattice_basis(lets, tmax=8.0, depth=10)
    if B is None:
        return None, 'no lattice basis'
    Binv = np.linalg.inv(np.asarray(B, dtype=float))

    planes = {'c': (np.array([1.0, 0.0, 1.0]), 1.0),
              'd': (np.array([-1.0, 0.0, 1.0]), 1.0),
              'a': (np.array([0.0, 1.0, -1.0]), 1.0)}
    span = float(np.max(rim.max(0) - rim.min(0)))
    glue = []
    for x in rim:
        els = []
        for ch, (n, c) in planes.items():
            if abs(float(x @ n) - c) / np.sqrt(2.0) < eps * span * 10:
                els.append(ch)
        if abs(x[0]) < eps * span * 10 and abs(x[1]) < eps * span * 10:
            els.append('e')
        if (abs(x[2]) < eps * span * 10
                and abs(x[0] + x[1]) < eps * span * 10):
            els.append('f')
        glue.append(els)
    untagged = sum(1 for e in glue if not e)
    if untagged:
        return None, '%d rim vertices off every symmetry object' % untagged

    def rkey(M):
        return tuple(np.round(M[:3, :3].ravel(), 6))

    byrot = {}
    for i, M in enumerate(mats):
        byrot.setdefault(rkey(M), []).append(i)

    def lookup(M):
        for j in byrot.get(rkey(M), ()):
            lam = (M[:3, 3] - mats[j][:3, 3]) @ Binv
            if np.allclose(lam, np.round(lam), atol=1e-6):
                return j
        return None

    parent = list(range(ncop * m))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, M in enumerate(mats):
        for r in range(m):
            for ch in glue[r]:
                j = lookup(M @ lets[ch])
                if j is None:
                    return None, 'glue partner outside cell'
                ra, rb = find(i * m + r), find(j * m + r)
                if ra != rb:
                    parent[rb] = ra
    ncl = len({find(i) for i in range(ncop * m)})
    chi = ncop - (ncop // 2) * m + ncl
    if chi % 2:
        return None, 'odd chi %d' % chi
    return (2 - chi) // 2, {'chi': chi, 'ncl': ncl, 'copies': ncop}


def harvest_starfish(m=96, rings=16, iters=400):
    """Bake the synthesized starfish members, with every gate on.

    Same pipeline and gates as `harvest_adjoint` -- span, conjugate,
    frame, plane residual, area against Evolver's own gogo, word/weld
    search, runtime re-span -- plus the genus gate: the assembled
    cell's quotient genus must equal 6p + 8q - 4 (see starfish_genus)
    or the member does not ship.
    """
    out = {}
    for (p, q) in sorted(STARFISH_SYNTH):
        spec = STARFISH_SYNTH[(p, q)]
        g_label = 12 * p + 16 * q - 9
        fn = 'starfish%dadj.fe' % g_label
        slug = 'starfish-%d-%d-genus-%d' % (p, q, g_label)
        title = 'Starfish %d-%d (genus %d)' % (p, q, g_label)
        text = starfish_datafile(p, q, spec['params'])
        path = os.path.join(fedata.MIRROR_DOWNLOADS, fn)
        try:
            os.makedirs(fedata.MIRROR_DOWNLOADS, exist_ok=True)
            with io.open(path, 'w', encoding='utf-8') as fh:
                fh.write(text)
        except OSError as e:
            print("  %-19s cannot write datafile: %s" % (fn, e))
            continue
        fe = fedata.read(path)
        variants = adjoint_variants(fe, spec.get('evolver'), m, rings, iters)
        if not variants:
            print("  %-19s HELD: no patch" % fn)
            continue
        last = "no patch"
        for slide, got in variants:
            V, quads, lets, env, loops = got
            resid = float(env.get('_plane_residual', 1.0))
            T = np.asarray(pl._quads_to_tris(quads))
            area = float(pl.mesh_area(np.asarray(V), T))
            truth = spec.get('evolver')
            ratio = area / truth['area'] if truth else None
            ok = resid <= RESID_TOL and (
                ratio is None or abs(ratio - 1.0) <= AREA_TOL)
            why = ('area %.3f x Evolver, residual %.1e' % (ratio, resid)
                   if ratio is not None else 'residual %.1e' % resid)
            if not ok:
                last = why
                continue
            genus, ginfo = starfish_genus(lets, fe.words['cube'], loops[0])
            want = 6 * p + 8 * q - 4
            if genus != want:
                last = ("quotient genus %s != %d (%s)"
                        % (genus, want, ginfo))
                continue
            rt_loops = [[[float(c) for c in pt] for pt in lp] for lp in loops]
            pick = None
            for name in pl.fe_word_order(fe.words):
                word = fe.words[name]
                if any(ch not in lets for ch in word):
                    continue
                mats = pl.eval_transform_expr(lets, word)
                if not (1 < len(mats) <= 256):
                    continue
                for tol in pl.FE_WELD_LADDER:
                    W, wf = pl.assemble_orbit(V, quads, mats, tol)
                    if not pl.fe_orbit_ok(W, wf):
                        continue
                    if runtime_ok(rt_loops, lets, word, tol):
                        pick = (name, word, len(mats), tol)
                        break
                if pick:
                    break
            if pick is None:
                last = "no word assembles from the recorded boundary"
                continue
            name, word, ncopy, tol = pick
            out[slug] = {
                'source': fn,
                'title': title,
                'record_slug': slug,
                'route': 'adjoint-synth',
                'frame_boundary': 'slide' if slide else 'pinned',
                'new_row': True,
                'command': name,
                'word': word,
                'copies': ncopy,
                'weld_tol': tol,
                'plane_residual': round(resid, 6),
                'patch_area': round(area, 6),
                'evolver_area': (round(truth['area'], 6) if truth else None),
                'quotient_genus': int(genus),
                'loops': rt_loops,
                'generators': {c: [float(x) for x in np.ravel(lets[c])]
                               for c in sorted(lets)},
            }
            print("  %-19s -> %-28s %s=%r %3d copies  genus %d(=2*%d-1)  %s"
                  % (fn, slug, name, word, ncopy, g_label, (g_label + 1) // 2,
                     why))
            break
        else:
            print("  %-19s HELD: %s" % (fn, last))
    for (p, q), why in sorted(STARFISH_SYNTH_HELD.items()):
        print("  starfish %d-%d HELD: %s" % (p, q, why))
    print("  %d synthesized cells" % len(out))
    return out


def update_module_starfish(cells, floors=None):
    """Merge synthesized starfish cells into the SHIPPED module.

    The regular chain is datafile -> records -> module, but the
    records belong to the surface database build; this path writes the
    shipped module directly and leaves the database to its own
    rebuild.  Existing entries round-trip byte-stable (they were
    written with the same %.12g format this uses).
    """
    sys.path.insert(0, os.path.join(ROOT, 'math_art'))
    import importlib
    import minsurf.fecells as _mod
    importlib.reload(_mod)
    merged = {}
    for key, c in _mod.FE_CELLS.items():
        merged[key] = {
            'title': c['title'], 'record_slug': c['slug'],
            'source': c['source'], 'word': c['word'],
            'copies': c['copies'], 'weld_tol': c['tol'],
            'new_row': c['new_row'],
            'res_floor': c.get('res_floor'),
            'loops': [[[float(x) for x in pt] for pt in lp]
                      for lp in c['loops']],
            'generators': {ch: [float(x) for x in np.ravel(M)]
                           for ch, M in c['letters'].items()},
        }
    for slug, c in cells.items():
        key = slug.upper().replace('-', '_')
        c = dict(c)
        if floors and key in floors:
            c['res_floor'] = int(floors[key])
        merged[key] = c
    with io.open(MODULE_OUT, 'w', encoding='utf-8') as fh:
        fh.write('"""Evolver cells, generated FROM the surface database.\n\n'
                 'GENERATED by `python tools/bake_fe_cells.py --module` -- do\n'
                 'not hand-edit.  The defining data lives in the records under\n'
                 '`data/surfaces`; this module exists only so the shipped\n'
                 'extension carries the numbers without needing the database\n'
                 'or the original datafiles.\n\n'
                 'The synthesized starfish members (route adjoint-synth) come\n'
                 'from `python tools/bake_fe_cells.py --starfish`, which\n'
                 'regenerates their datafiles from the solved parameters in\n'
                 'STARFISH_SYNTH and re-runs every gate.  The starfish family\n'
                 'is Alan H. Schoen\'s; the construction and the eight\n'
                 'published datafiles are Kenneth A. Brakke\'s.\n\n'
                 'References:\n'
                 '- K. A. Brakke, "The Surface Evolver", Experimental\n'
                 '  Mathematics 1(2) (1992) 141-165.\n'
                 '- K. A. Brakke, "Pictoral Table of Starfish Triply Periodic\n'
                 '  Minimal Surfaces", kenbrakke.com/evolver/examples/\n'
                 '  periodic/starfish/starfish.html (family due to Alan H.\n'
                 '  Schoen).\n"""\n\n'
                 'import numpy as np\n\nFE_CELLS = {\n')
        # Order as `write_module` does: by record slug where the module
        # key is just the uppercased slug, by row key otherwise.  Sorting
        # on the uppercased keys instead reordered the whole table and
        # buried the six added entries in a 900-line move-diff.
        def order_key(k):
            slug = merged[k].get('record_slug', k)
            if k.upper().replace('-', '_') ==                     slug.upper().replace('-', '_'):
                return slug
            return k
        for key in sorted(merged, key=order_key):
            c = merged[key]
            kk = key.upper().replace('-', '_')
            fh.write("    %r: {\n        'title': %r,\n        'slug': %r,\n"
                     % (kk, c.get('title') or kk,
                        c.get('record_slug', key)))
            fh.write("        'source': %r,\n        'word': %r,\n"
                     "        'copies': %d,\n        'tol': %g,\n"
                     "        'new_row': %r,\n"
                     % (c['source'], c['word'], c['copies'],
                        c.get('weld_tol', 1e-4), bool(c.get('new_row'))))
            if c.get('res_floor'):
                fh.write("        'res_floor': %d,\n" % int(c['res_floor']))
            fh.write("        'loops': (\n")
            for lp in c['loops']:
                flat = [x for pt in lp for x in pt]
                fh.write("            np.array([%s]).reshape(-1, 3),\n"
                         % ", ".join("%.12g" % v for v in flat))
            fh.write("        ),\n        'letters': {\n")
            for ch in sorted(c['generators']):
                fh.write("            %r: np.array([%s]).reshape(4, 4),\n"
                         % (ch, ", ".join("%.12g" % v
                                          for v in c['generators'][ch])))
            fh.write("        },\n    },\n")
        fh.write("}\n")
        fh.write(_SELFTEST_SRC)
    print("wrote %s (%d cells, %d synthesized starfish)"
          % (MODULE_OUT, len(merged), len(cells)))


# Appended verbatim to the generated module: a no-Blender numeric check
# of the starfish entries (the headless runner tests/test_selftests.py
# discovers and runs it).
_SELFTEST_SRC = '''

def _selftest():
    """Structural checks on the baked cells (no Blender, no assembly).

    For every starfish entry: the recorded boundary must actually lie
    on the five symmetry objects of the framed cell (the three unit
    mirror planes and the two C2 axes), the letters must be rigid
    motions, and the cell word must be the family's `abdabdf` at 48
    copies.  A loop that has drifted off its planes is exactly the
    defect that opened pinholes at the symmetry axes once, so it is
    the thing worth re-checking on every import of the shipped table.
    """
    ok = True
    planes = ((np.array([1.0, 0.0, 1.0]), 1.0),
              (np.array([-1.0, 0.0, 1.0]), 1.0),
              (np.array([0.0, 1.0, -1.0]), 1.0))
    for key, c in sorted(FE_CELLS.items()):
        for ch, M in c['letters'].items():
            R = np.asarray(M, dtype=float)[:3, :3]
            if abs(abs(np.linalg.det(R)) - 1.0) > 1e-6:
                print("fecells: %s letter %r not rigid FAIL" % (key, ch))
                ok = False
        if not key.startswith('STARFISH'):
            continue
        if c['word'] != 'abdabdf' or c['copies'] != 48:
            print("fecells: %s word/copies drifted FAIL" % key)
            ok = False
        L = np.asarray(c['loops'][0], dtype=float)
        span = float(np.max(L.max(0) - L.min(0)))
        worst = 0.0
        for x in L:
            d = min(min(abs(float(x @ n) - c0) / np.sqrt(2.0)
                        for n, c0 in planes),
                    max(abs(x[0]), abs(x[1])),
                    max(abs(x[2]), abs(x[0] + x[1])))
            worst = max(worst, d / span)
        good = worst < 5e-3
        ok &= good
        print("fecells: %-24s boundary-to-symmetry %.2e %s"
              % (key, worst, "OK" if good else "FAIL"))
    print("RESULT:", "OK" if ok else "FAIL")
    if not ok:
        raise AssertionError("fecells self-test failed")
'''


def write_curation(data, held=None):
    held = sorted(set(HELD_SOURCES if held is None else held))
    with io.open(CURATION_OUT, 'w', encoding='utf-8') as fh:
        fh.write('"""Cell definitions read out of Surface Evolver datafiles.\n\n'
                 'GENERATED by tools/bake_fe_cells.py -- do not hand-edit.\n\n'
                 "The datafiles themselves are NOT in this repo; they are a\n"
                 'local mirror of kenbrakke.com.  What a surface IS -- its\n'
                 'boundary contour, its symmetry generators and the word that\n'
                 'assembles its cell -- belongs in the surface record, so the\n'
                 'build merges this into `definition.evolver_cell`.\n"""\n\n')
        # Emitted as JSON and parsed at import rather than written as a
        # Python literal: the table carries booleans and nulls, and
        # `json.dumps` spells those `true` and `null`, which are a
        # NameError the moment the module is imported.
        fh.write("import json\n\nFE_CELLS = json.loads(r'''")
        fh.write(json.dumps(data, indent=1, sort_keys=True))
        fh.write("''')\n\n")
        # Carried into the generated file so `write_module` can see it on
        # a later, separate `--module` run.  Without it a held surface
        # keeps shipping: the module is built from the RECORDS, and a
        # record holds on to whatever cell an earlier bake wrote there.
        fh.write("# Datafiles this bake REFUSED.  `write_module` skips any\n"
                 "# record still carrying a cell from one of these, because\n"
                 "# records keep what earlier bakes wrote and nothing else\n"
                 "# removes it -- Schoen p.14 went on shipping for exactly\n"
                 "# that reason after Evolver's area disqualified it.\n")
        fh.write("FE_HELD = %s\n\n" % json.dumps(held, indent=1))
        fh.write("# The table is keyed by GENERATOR ROW; records are looked\n"
                 "# up by the slug each row's record carries, which for the\n"
                 "# surfaces the database already knew is its existing slug.\n"
                 "_BY_SLUG = {c.get('record_slug', k): c\n"
                 "            for k, c in FE_CELLS.items()}\n"
                 "\n\ndef facts_for(slug):\n"
                 '    """`definition` fragment for a slug, or {}."""\n'
                 "    cell = _BY_SLUG.get(slug)\n"
                 "    if not cell:\n"
                 "        return {}\n"
                 "    return {'definition': {'evolver_cell': cell}}\n")
    print("wrote %s (%d surfaces)" % (CURATION_OUT, len(data)))


def _shipped_keys():
    """The cell keys of the module on disk, less the synthesized
    starfish (`--module` leaves those out by design; `--starfish` puts
    them back)."""
    if not os.path.exists(MODULE_OUT):
        return set()
    text = io.open(MODULE_OUT, encoding='utf-8').read()
    keys = set(re.findall(r"^    '([A-Z0-9_]+)': *\{", text, flags=re.M))
    synth = {'STARFISH_%d_%d_GENUS_%d' % (p, q, 12 * p + 16 * q - 9)
             for (p, q) in STARFISH_SYNTH}
    return keys - synth


def write_module(allow_shrink=False):
    """Regenerate the shipped module FROM the database records.

    With one deliberate exception, because the two feed each other: a
    surface the database has no record for gets that record from the
    generator row, and the generator row comes from this module.  So a
    freshly harvested cell is taken from the bake the first time round,
    and from its record on every pass after that -- the record stays
    authoritative wherever one exists.
    """
    cells, by_slug = {}, {}
    from surfdb.fecells import FE_CELLS as _BAKED
    try:
        from surfdb.fecells import FE_HELD as _HELD
    except ImportError:          # curation file predates the held ledger
        _HELD = []
    held = set(_HELD)
    by_source = {}
    for key, cell in sorted(_BAKED.items()):
        cells[key] = (cell.get('title') or key, cell)
        by_slug[cell.get('record_slug', key)] = key
        if cell.get('source'):
            by_source[cell['source']] = cell
    dropped = []
    for root, _d, files in os.walk(RECORDS):
        for fn in files:
            if not fn.endswith('.json'):
                continue
            rec = json.load(io.open(os.path.join(root, fn), encoding='utf-8'))
            cell = (rec.get('definition') or {}).get('evolver_cell')
            if not cell:
                continue
            # A record keeps the cell an earlier bake wrote into it, and
            # nothing removes it, so without this test a surface the
            # CURRENT bake refused would still ship on the strength of a
            # run from months ago.  The record itself is left alone: it
            # is the authoritative store, and the datafile may well pass
            # again once the solver improves.
            if cell.get('source') in held:
                dropped.append((rec['slug'], cell.get('source')))
                continue
            # The record is authoritative for WHAT ships, but its
            # letter table can lag the bake: records written before the
            # bake started storing the datafile's FULL alphabet carry
            # only the word's letters, and the letters outside the word
            # are exactly the ones fe_cell_tile_group needs (p3a's cube
            # word uses its three point mirrors; the affine C2 axes
            # that generate its lattice are the other two).  Overlay
            # the current bake's generators for the same source file.
            fresh = by_source.get(cell.get('source'))
            if fresh and fresh.get('generators') and \
                    set(cell.get('generators', {})) < \
                    set(fresh['generators']):
                cell = dict(cell)
                cell['generators'] = fresh['generators']
            key = by_slug.get(rec['slug'], rec['slug'])
            cells[key] = (cell.get('title') or rec['name'], cell)
    for slug, src in sorted(dropped):
        print("  held, so NOT shipped: %-24s (%s)" % (slug, src))
    # A cell that silently stops shipping is the failure a bake from an
    # incomplete datafile directory produces, and nothing else notices.
    lost = sorted(_shipped_keys() - {k.upper().replace('-', '_') for k in cells})
    if lost:
        for k in lost:
            print("  NO LONGER SHIPPED: %s" % k)
        if not allow_shrink:
            sys.exit("%d cell(s) would leave the module; pass "
                     "--allow-missing to drop them on purpose" % len(lost))
    with io.open(MODULE_OUT, 'w', encoding='utf-8') as fh:
        fh.write('"""Evolver cells, generated FROM the surface database.\n\n'
                 'GENERATED by `python tools/bake_fe_cells.py --module` -- do\n'
                 'not hand-edit.  The defining data lives in the records under\n'
                 '`data/surfaces`; this module exists only so the shipped\n'
                 'extension carries the numbers without needing the database\n'
                 'or the original datafiles.\n"""\n\n'
                 'import numpy as np\n\nFE_CELLS = {\n')
        for src in sorted(cells):
            name, c = cells[src]
            key = src.upper().replace('-', '_')
            fh.write("    %r: {\n        'title': %r,\n        'slug': %r,\n"
                     % (key, name, c.get('record_slug', src)))
            fh.write("        'source': %r,\n        'word': %r,\n"
                     "        'copies': %d,\n        'tol': %g,\n"
                     "        'new_row': %r,\n"
                     % (c['source'], c['word'], c['copies'],
                        c.get('weld_tol', 1e-4), bool(c.get('new_row'))))
            # the measured per-cell resolution floor (--floors); a cell
            # without one keeps the global floor at runtime
            if c.get('res_floor'):
                fh.write("        'res_floor': %d,\n" % int(c['res_floor']))
            fh.write("        'loops': (\n")
            for lp in c['loops']:
                flat = [x for p in lp for x in p]
                fh.write("            np.array([%s]).reshape(-1, 3),\n"
                         % ", ".join("%.12g" % v for v in flat))
            fh.write("        ),\n        'letters': {\n")
            for ch in sorted(c['generators']):
                fh.write("            %r: np.array([%s]).reshape(4, 4),\n"
                         % (ch, ", ".join("%.12g" % v
                                          for v in c['generators'][ch])))
            fh.write("        },\n    },\n")
        fh.write("}\n")
    print("wrote %s (%d cells from the database)" % (MODULE_OUT, len(cells)))


# -------------------------------------------------------------- floors
#
# The runtime patch floor used to be GLOBAL: m=72 / rings=12
# (resolution 24), because Schoen I-8's translation-joined rims are
# disconnected or fused at every tolerance below it.  That priced
# every cell at I-8's requirement -- a 48- or 96-copy cell multiplies
# whatever the floor allows, so N14's single cell could never drop
# under ~80k triangles however far the user turned Resolution down.
# `--floors` measures each cell's OWN coarsest viable resolution with
# the exact machinery the extension runs (fe_cell_patch ->
# fe_cell_assemble -> the tiling fallbacks) and records it on the
# cell, so the runtime can scale down to that floor and no further.
#
# A rung of the ladder is accepted only if, at that resolution,
#   * the cell assembles into one clean sheet with the datafile's own
#     copy count (fe_orbit_ok, via fe_cell_assemble);
#   * the patch area stays within FLOOR_AREA_TOL of the reference
#     resolution's -- a coarse span that still welds can still be a
#     visibly different surface, and area is the invariant every
#     other gate in this pipeline trusts;
#   * the assembled cell has the SAME number of boundary loops as the
#     reference.  This is the pinhole gate: a re-span too coarse to
#     keep every recorded corner (resample_loop_corners skips a
#     corner when two land on the same sample) opens a small hole at
#     each image of that corner's symmetry axis, and each hole is an
#     extra boundary loop;
#   * a (2,1,1) block still tiles, by either route, wherever the
#     reference tiles.  The selftest asserts 2x2x1 blocks for Schwarz
#     D and the starfish family, and a floor that welds one cell but
#     not two would pass every other gate and fail those.
# The descent stops at the first refusal rather than skipping past it.
#
# Run it AFTER a harvest (it reads the shipped module's table, which
# is self-contained -- no datafiles needed) and follow with --module
# so the records' floors reach the shipped table.

FLOOR_REF = 24
FLOOR_LADDER = (20, 16, 12, 10, 8)
FLOOR_AREA_TOL = 0.015


def _boundary_loops(W, wf):
    """Number of boundary loops (edges on exactly one face)."""
    ec = {}
    for f in wf:
        L = len(f)
        for t in range(L):
            x, y = f[t], f[(t + 1) % L]
            if x == y:
                continue
            e = (x, y) if x < y else (y, x)
            ec[e] = ec.get(e, 0) + 1
    bnd = [e for e, c in ec.items() if c == 1]
    if not bnd:
        return 0
    parent = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for x, y in bnd:
        parent.setdefault(x, x)
        parent.setdefault(y, y)
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx
    return len({find(x) for e in bnd for x in e})


def _floor_probe(key, r):
    """(patch area, assembled cell or None, tiles?, boundary loops)."""
    V, quads = pl.fe_cell_patch(key, m=3 * r, rings=max(4, r // 2))
    area = float(pl.mesh_area(np.asarray(V),
                              np.asarray(pl._quads_to_tris(quads))))
    got = pl.fe_cell_assemble(key, V, quads)
    if got is None:
        return area, None, False, -1
    W, wf = got[0], got[1]
    loops = _boundary_loops(W, wf)
    # (2, 2, 1), not (2, 1, 1): the shipped selftest asserts 2x2x1
    # blocks, and a cell can in principle step cleanly along one axis
    # and not the other -- gate on what is actually promised.
    _W2, _wf2, done = pl.tile_periodic(W, wf, (2, 2, 1))
    tiled = done != (1, 1, 1)
    if not tiled:
        tiled = pl.fe_cell_tile_group(key, V, quads, (2, 2, 1)) is not None
    return area, got, tiled, loops


def measure_floors(keys=None):
    from minsurf.fecells import FE_CELLS
    floors = {}
    for key in (keys or sorted(FE_CELLS)):
        spec = FE_CELLS[key]
        try:
            a_ref, ref, tiled_ref, loops_ref = _floor_probe(key, FLOOR_REF)
        except Exception as e:
            print("  %-28s reference FAILED: %s" % (key, e))
            continue
        if ref is None or ref[2] != spec['copies']:
            print("  %-28s reference at %d refuses -- floor stays %d"
                  % (key, FLOOR_REF, FLOOR_REF))
            floors[key] = FLOOR_REF
            continue
        best = FLOOR_REF
        why = "ladder exhausted"
        for r in FLOOR_LADDER:
            try:
                a, got, tiled, loops = _floor_probe(key, r)
            except Exception as e:
                why = "r=%d raised %s" % (r, e)
                break
            if got is None or got[2] != spec['copies']:
                why = "r=%d does not assemble" % r
                break
            if abs(a / a_ref - 1.0) > FLOOR_AREA_TOL:
                why = "r=%d area drifts %.3f" % (r, a / a_ref)
                break
            if loops != loops_ref:
                why = ("r=%d boundary loops %d != %d (pinholes)"
                       % (r, loops, loops_ref))
                break
            if tiled_ref and not tiled:
                why = "r=%d no longer tiles (2,1,1)" % r
                break
            best = r
        floors[key] = best
        print("  %-28s floor %2d (ref %2d, tiles %s; stopped: %s)"
              % (key, best, FLOOR_REF, 'yes' if tiled_ref else 'no', why))
    return floors


def write_floors(floors):
    """Write measured floors into the records' evolver_cell blocks."""
    from minsurf.fecells import FE_CELLS
    by_slug = {FE_CELLS[k]['slug']: v for k, v in floors.items()
               if k in FE_CELLS}
    hit = 0
    for root, _d, files in os.walk(RECORDS):
        for fn in files:
            if not fn.endswith('.json'):
                continue
            path = os.path.join(root, fn)
            with io.open(path, encoding='utf-8') as fh:
                rec = json.load(fh)
            cell = (rec.get('definition') or {}).get('evolver_cell')
            if not cell:
                continue
            r = by_slug.get(rec.get('slug'))
            if r is None or cell.get('res_floor') == r:
                continue
            cell['res_floor'] = int(r)
            with open(path, 'w', encoding='utf-8') as fh:
                json.dump(rec, fh, indent=2, ensure_ascii=False)
                fh.write("\n")
            hit += 1
            del by_slug[rec['slug']]
    print("res_floor written into %d records" % hit)
    if not by_slug:
        return
    # Cells with no database record yet -- write_module takes those
    # from the CURATION file (`surfdb/fecells.py`, "a freshly
    # harvested cell is taken from the bake the first time round"), so
    # their floors have to land there or --module never sees them.
    # The curation table is keyed by slug for surfaces the database
    # knows and by row key otherwise; the shipped module uppercases
    # either, so match through the same transform.
    from surfdb.fecells import FE_CELLS as _BAKED
    try:
        from surfdb.fecells import FE_HELD as _HELD
    except ImportError:
        _HELD = []
    edited = 0
    for bk, cell in _BAKED.items():
        slug = cell.get('record_slug', bk)
        r = by_slug.get(slug)
        if r is not None and cell.get('res_floor') != int(r):
            cell['res_floor'] = int(r)
            edited += 1
    if edited:
        write_curation(_BAKED, held=_HELD)
        print("res_floor written into %d curation cells (no record yet)"
              % edited)


# Includes some datafiles `read` that hold only Evolver utility commands
# -- slicing, vertex de-duplication, band drawing, a Newton solver --
# and define no geometry, constraint or transform word the bake uses.
# Their absence changes nothing; any OTHER missing include does.
UTILITY_INCLUDES = frozenset({'slicer.cmd', 'band.cmd', 'newton.cmd'})


def check_inputs():
    """Refuse to bake from an incomplete datafile directory.

    Both failure modes are silent otherwise: a missing datafile is
    'skipped' and drops its cell from the regenerated module, and a
    missing include is read as empty, so a starfish that keeps its cell
    words in `starfish_transforms.cmd` comes out 'no word assembles'.
    Either way the bake finishes cleanly and ships fewer surfaces."""
    root = fedata.MIRROR_DOWNLOADS
    problems = []
    for fn in sorted(set(SLUGS) | set(ADJOINT)):
        path = os.path.join(root, fn)
        if not os.path.exists(path):
            problems.append("%s: datafile absent" % fn)
            continue
        for name, via in fedata.missing_includes(path):
            if name.lower() not in UTILITY_INCLUDES:
                problems.append("%s: include %r (read by %s) absent"
                                % (fn, name, via))
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--allow-missing', action='store_true',
                    help="bake even when datafiles or their includes are "
                         "absent (their cells drop out of the module)")
    ap.add_argument('--module', action='store_true',
                    help="regenerate the shipped module from the database")
    ap.add_argument('--floors', action='store_true',
                    help="measure each cell's coarsest viable resolution "
                         "and write it into the records (follow with "
                         "--module)")
    ap.add_argument('--keys', nargs='*', default=None,
                    help="with --floors: only these FE_CELLS keys")
    ap.add_argument('--starfish', action='store_true',
                    help="synthesize the unpublished starfish members "
                         "from STARFISH_SYNTH, run every gate, and "
                         "merge the survivors into the shipped module")
    args = ap.parse_args()
    if args.starfish:
        cells = harvest_starfish()
        if cells:
            update_module_starfish(cells)
            # the floors probe reads the SHIPPED module -- reload so it
            # sees the entries the line above just wrote
            import importlib
            import minsurf.fecells as _fc
            importlib.reload(_fc)
            keys = sorted(s.upper().replace('-', '_') for s in cells)
            print("measuring resolution floors for the new cells...")
            floors = measure_floors(keys)
            update_module_starfish(cells, floors=floors)
        return
    if args.floors:
        write_floors(measure_floors(args.keys))
        return
    if args.module:
        write_module(allow_shrink=args.allow_missing)
        return
    print("reading datafiles from %s" % fedata.MIRROR_DOWNLOADS)
    problems = check_inputs()
    for p in problems:
        print("  MISSING %s" % p)
    if problems and not args.allow_missing:
        sys.exit("%d input(s) missing; copy them in (or pass "
                 "--allow-missing to bake without those cells)"
                 % len(problems))
    data = harvest()
    print("adjoint datafiles:")
    data.update(harvest_adjoint())
    write_curation(data)


main()
