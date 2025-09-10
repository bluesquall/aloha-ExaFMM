#!/usr/bin/env python

# adapted from:
#   https://nbviewer.org/github/exafmm/exafmm-t/blob/master/examples/python/laplace.ipynb

import os
import numpy as np
import exafmm.laplace as laplace

print(laplace.__doc__)

ns = int(1e5) # sources
nt = int(2e5) # targets
fn_precompute = "aloha_laplace.dat"

src = laplace.init_sources(np.random.random((ns, 3)), np.random.random(ns))
tgt = laplace.init_targets(np.random.random((nt, 3)))

print(f"sources: {type(src)} of {type(src[0])}")
print(f"targets: {type(tgt)} of {type(tgt[0])}")

# print(dir(tgt[0]))

fmm = laplace.LaplaceFmm(p=10, ncrit=200, filename=fn_precompute)
tree = laplace.setup(src, tgt, fmm)
sz_precompute = os.path.getsize(fn_precompute)

print(type(tree))
print(f"precompute file {fn_precompute} is now {sz_precompute} bytes")

tgt_pg = laplace.evaluate(tree, fmm, verbose=True)

print(fmm.verify(tree.leafs)) # Shouldn't this be called leaves?

ib = np.random.randint(0, nt)
tb = tgt[ib]
tpg = tgt_pg[ib]

# tb = tgt[np.random.randint(0, nt)]
# tpg = tgt_pg[tb.ibody]

print(f"target body {tb.ibody}, at ({tb.X[0]}, {tb.X[1]}, {tb.X[2]}) has potential {tpg[0]} and gradient ({tpg[1]}, {tpg[2]}, {tpg[3]})")

# In an inviscid vortex application, the free vortex strengths would remain constant, but the locations would advect with the flow, and the bound vortex strengths would need to be solved by imposing a tangent flow boundary condition.
