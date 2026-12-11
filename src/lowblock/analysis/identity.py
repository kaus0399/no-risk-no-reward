"""Clubs and players leave the package as hashes only, never as a name or a provider id. The hashes are pseudonymous, not
anonymous: anyone holding the provider's ids can recompute them."""
import hashlib

import numpy as np


def hashed(ids, kind):
    """A stable 10-character hash per id; `kind` ('club', 'player') keeps a club's and a player's hashes apart."""
    return np.array([hashlib.sha1(f"{kind}:{int(i)}".encode()).hexdigest()[:10] for i in np.asarray(ids)])
