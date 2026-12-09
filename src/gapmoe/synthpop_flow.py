"""Single-sightline, normalized joint event density trained from SynthPopEvents."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from flowjax.distributions import Normal
from flowjax.flows import masked_autoregressive_flow
from flowjax.train import fit_to_data
from paramax import unwrap

from .density.flow_backend import StandardTransform


def _network(seed):
    return masked_autoregressive_flow(jax.random.key(seed), base_dist=Normal(jnp.zeros(5)),
                                      flow_layers=4, nn_width=32, nn_depth=1)


def _weighted_loss(params, static, x, weights, *, key):
    distribution = unwrap(eqx.combine(params, static))
    return -jnp.mean(weights * distribution.log_prob(x))


@dataclass
class SynthPopFlow:
    """Joint density in dML dDL dDS dmu_N dmu_E, at a fixed field and selection."""

    flow: object
    transform: StandardTransform
    field: tuple[float, float]
    selection: str
    seed: int

    @classmethod
    def fit(cls, events, *, selection, seed=0, epochs=50, batch_size=256):
        """Fit normalized event shapes by weighted maximum likelihood."""
        if not isinstance(selection, str) or not selection.strip():
            raise ValueError("describe the input catalogs and their selection")
        field = (float(events.meta["l_deg"]), float(events.meta["b_deg"]))
        w = np.asarray(events["weight"], dtype=float)
        if not np.isfinite(w).all() or np.any(w < 0) or not (w > 0).any():
            raise ValueError("event weights must be nonnegative, finite and have positive total")
        positive = w > 0
        w = w[positive]
        if epochs < 1 or batch_size < 1 or len(w) < 10 * batch_size:
            raise ValueError("need positive epochs and batch_size, and at least 10 batches")
        ml, dl, ds, north, east = (np.asarray(events[k])[positive] for k in
                                   ("ML", "DL", "DS", "mu_N", "mu_E"))
        if not (np.all(ml > 0) and np.all(dl > 0) and np.all(ds > dl)):
            raise ValueError("require ML > 0 and 0 < DL < DS")
        x = np.column_stack((np.log(ml), np.log(dl), np.log(ds-dl), north, east))
        mean = np.average(x, weights=w, axis=0)
        std = np.sqrt(np.average((x-mean)**2, weights=w, axis=0))
        if not np.all(np.isfinite(std) & (std > 0)):
            raise ValueError("training coordinates need finite values and positive variance")
        transform = StandardTransform(tuple(mean), tuple(std))
        flow, losses = fit_to_data(
            jax.random.key(seed+1), _network(seed),
            data=(transform.apply(x), jnp.asarray(w / w.mean())), loss_fn=_weighted_loss,
            max_epochs=epochs, batch_size=batch_size, show_progress=False,
        )
        if not all(np.isfinite(values).all() for values in losses.values()):
            raise FloatingPointError("nonfinite SynthPop flow training loss")
        return cls(flow, transform, field, selection, seed)

    def log_density(self, ML, DL, DS, mu_N, mu_E):
        ml, dl, ds, north, east = jnp.broadcast_arrays(ML, DL, DS, mu_N, mu_E)
        x = jnp.stack((ml, dl, ds-dl, north, east), axis=-1)
        valid = jnp.isfinite(x).all(axis=-1) & (x[..., :3] > 0).all(axis=-1)
        safe = jnp.where(valid[..., None], x, 1.)
        logs = jnp.log(safe[..., :3])
        z = self.transform.apply(jnp.concatenate((logs, safe[..., 3:]), axis=-1))
        logdet = -logs.sum(axis=-1) - jnp.log(jnp.asarray(self.transform.std)).sum()
        return jnp.where(valid, self.flow.log_prob(z) + logdet, -jnp.inf)

    def sample(self, key, size):
        """Equal-weight event draws, ordered ML, DL, DS, mu_N, mu_E."""
        z = self.flow.sample(key, (size,))
        raw = z * jnp.asarray(self.transform.std) + jnp.asarray(self.transform.mean)
        ml, dl, gap = jnp.exp(raw[:, :3]).T
        return jnp.column_stack((ml, dl, dl + gap, raw[:, 3:]))

    def save(self, path):
        """Atomically save a single field checkpoint (JSON header and Equinox leaves)."""
        path = Path(path)
        metadata = dict(schema="gapmoe-synthpop-flow-v1", field=self.field, selection=self.selection,
                        seed=self.seed, transform=asdict(self.transform),
                        x64=any(getattr(x, "dtype", None) == np.float64
                                for x in jax.tree.leaves(self.flow)))
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            try:
                file.write((json.dumps(metadata) + "\n").encode())
                eqx.tree_serialise_leaves(file, self.flow)
                file.flush()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as file:
            meta = json.loads(file.readline())
            if meta["schema"] != "gapmoe-synthpop-flow-v1":
                raise ValueError("unsupported SynthPop flow schema")
            precision = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
            with precision(meta["x64"]):
                flow = eqx.tree_deserialise_leaves(file, _network(meta["seed"]))
        return cls(flow, StandardTransform.from_json(meta["transform"]), tuple(meta["field"]),
                   meta["selection"], meta["seed"])
