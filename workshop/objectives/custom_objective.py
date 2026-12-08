"""Template for a custom objective. Use it in the YAML file as ``- name: objectives/custom_objective.py``."""
import jax
import jax.numpy as jnp

from biosym.objectives.base_objective import BaseObjective


class Objective(BaseObjective):
    """
    TODO: describe what this objective minimizes.

    Parameters
    ----------
    model : BiosymModel
        The model of the optimization problem.
    settings : dict
        Settings of the collocation problem, for example ``settings["nnodes"]``.
    **kwargs : dict
        Additional keyword arguments that can be passed to the objective.
    """

    def __init__(self, model, settings, **kwargs):
        # Further arguments of this function can be set under "args" in the YAML file.
        self.model = model
        self.settings = settings

        # TODO: prepare what you need, for example indices of coordinates
        # example: 
        # self.pelvis_tilt_idx = model.coordinates.names.index("q_pelvis_tilt")
        # des_pelvis_tilt = kwargs.get("des_pelvis_tilt", 5.0) # check if the user provided a desired pelvis tilt, otherwise use 0.0

    def _get_info(self):
        """Name of the term and the variables it needs."""
        return {"name": "custom_objective", "required_variables": {"states": ["model"]}}

    def _objective(self, states, globals_):
        """
        Compute the value of the objective.

        Parameters
        ----------
        states : States
            States at all nodes, for example ``states.q`` with shape (nodes, coordinates).
        globals_ : Globals
            Values that are the same for all nodes: ``globals_.dur`` and ``globals_.speed``.

        Returns
        -------
            One number (the smaller, the better). Use ``jax.numpy`` only.
        """
        pass  
        # TODO: implement the objective function here. Use jax.numpy only. 
        # Hint: indexing on states: states.q[:self.settings["nnodes"], coordinate_index] gives you the values of a coordinate over all nodes.

    def get_objfun(self):
        """Return the objective function."""
        return jax.jit(self._objective)

    def get_gradient(self):
        """Return the gradient; JAX derives it automatically."""
        return jax.jit(jax.grad(self._objective, argnums=[0, 1]))
