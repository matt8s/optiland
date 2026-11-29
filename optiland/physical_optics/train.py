"""Bounded scalar phase-screen adapter for sequential Optiland systems."""

from __future__ import annotations

import math
from copy import copy
from numbers import Integral, Real
from typing import TYPE_CHECKING, cast

import optiland.backend as be
from optiland.backend.utils import is_torch_tensor
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.even_asphere import EvenAsphere
from optiland.geometries.plane import Plane
from optiland.geometries.standard import StandardGeometry
from optiland.interactions.phase_interaction_model import PhaseInteractionModel
from optiland.interactions.refractive_reflective_model import RefractiveReflectiveModel
from optiland.interactions.thin_lens_interaction_model import ThinLensInteractionModel
from optiland.materials.abbe import AbbeMaterial, AbbeMaterialE
from optiland.materials.base import BaseMaterial
from optiland.phase.constant import ConstantPhaseProfile
from optiland.phase.radial import RadialPhaseProfile
from optiland.physical_apertures import (
    EllipticalAperture,
    RadialAperture,
    RectangularAperture,
)
from optiland.physical_optics.field import ScalarField, _cast_real_like
from optiland.propagation.homogeneous import HomogeneousPropagation
from optiland.surfaces.image_surface import ImageSurface
from optiland.surfaces.standard_surface import Surface

if TYPE_CHECKING:
    from optiland._types import BEArray, BEArrayT, ScalarOrArray
    from optiland.optic import Optic
    from optiland.phase.base import BasePhaseProfile
    from optiland.physical_apertures.base import BaseAperture


def _real_value(value: object, name: str, *, allow_infinite: bool = False) -> float:
    """Read scalar metadata, never a sampled field, for preflight validation."""
    if isinstance(value, Real):
        result = float(value)
    elif isinstance(value, be.ndarray):
        if (be.get_backend() == "torch") != is_torch_tensor(value):
            raise ValueError(f"{name} must belong to the active backend.")
        complex_value = (
            value.is_complex() if is_torch_tensor(value) else value.dtype.kind == "c"
        )
        if complex_value or be.size(value) != 1:
            raise ValueError(f"{name} must be a real scalar (no multi-configuration).")
        scalar = value.detach() if is_torch_tensor(value) else value
        result = float(scalar.item())
    else:
        raise ValueError(f"{name} must be a real scalar.")
    if math.isnan(result) or (not allow_infinite and not math.isfinite(result)):
        raise ValueError(f"{name} must be finite.")
    return result


def _field_parameter(
    value: ScalarOrArray, data: BEArray, name: str, *, nonzero: bool = False
) -> BEArray:
    """Cast a finite parameter without silently changing it to infinity or zero."""
    if not isinstance(value, be.ndarray):
        device = {"device": data.device} if is_torch_tensor(data) else {}
        value = be.asarray(value, dtype=data.real.dtype, **device)
    value = _cast_real_like(value, data).reshape(())
    if _real_value(value, name) == 0 and nonzero:
        raise ValueError(f"{name} must be nonzero.")
    return value


def _validate_coefficients(coefficients: object, name: str) -> None:
    if isinstance(coefficients, (list, tuple)):
        values = coefficients
    elif isinstance(coefficients, be.ndarray) and getattr(coefficients, "ndim", 0) == 1:
        values = cast("BEArray", coefficients)
    else:
        raise ValueError(f"{name}s must be a scalar sequence.")
    for coefficient in values:
        _real_value(coefficient, name)


def _validate_aperture(aperture: BaseAperture | None, label: str) -> None:
    if aperture is None:
        return
    if type(aperture) is RadialAperture:
        lower = _real_value(aperture.r_min, f"{label} aperture r_min")
        upper = _real_value(aperture.r_max, f"{label} aperture r_max")
        if not 0 <= lower <= upper:
            raise ValueError(f"{label}: aperture requires 0 <= r_min <= r_max.")
    elif type(aperture) is RectangularAperture:
        for axis in ("x", "y"):
            lower = _real_value(getattr(aperture, f"{axis}_min"), label)
            upper = _real_value(getattr(aperture, f"{axis}_max"), label)
            if lower > upper:
                raise ValueError(f"{label}: aperture minimum exceeds maximum.")
    elif type(aperture) is EllipticalAperture:
        for name in ("a", "b", "offset_x", "offset_y"):
            value = _real_value(getattr(aperture, name), f"{label} aperture {name}")
            if name in ("a", "b") and value <= 0:
                raise ValueError(f"{label}: ellipse semi-axes must be positive.")
    else:
        raise ValueError(
            f"{label}: unsupported physical aperture {type(aperture).__name__}."
        )


def _index(
    material: BaseMaterial,
    wavelength_um: float,
    label: str,
) -> float:
    """Evaluate on a shallow material view to leave source caches untouched."""
    view = copy(material)
    view._n_cache, view._k_cache, view._cache_context = {}, {}, None
    if isinstance(view, (AbbeMaterial, AbbeMaterialE)):
        # Evaluation updates derived coefficients on these native models.
        view.model = copy(view.model)
    for property_name in ("n", "k"):
        bounds = view.spectral_range(property_name)
        if bounds is not None and not bounds[0] <= wavelength_um <= bounds[1]:
            raise ValueError(
                f"{label}: wavelength is outside the material {property_name} range."
            )
    index = _real_value(view.n(wavelength_um), f"{label} refractive index")
    extinction = _real_value(view.k(wavelength_um), f"{label} extinction coefficient")
    if index <= 0 or extinction != 0:
        raise ValueError(
            f"{label}: only positive, real, lossless indices are supported."
        )
    return index


def _validate_profile(profile: BasePhaseProfile, label: str) -> None:
    """Whitelist native, audited radian-valued analytic profiles only."""
    if type(profile) is ConstantPhaseProfile:
        _real_value(profile.phase, f"{label} constant phase")
    elif type(profile) is RadialPhaseProfile:
        _validate_coefficients(profile.coefficients, f"{label} radial coefficient")
    else:
        raise ValueError(
            f"{label}: unsupported phase profile {type(profile).__name__}; "
            "only native ConstantPhaseProfile and RadialPhaseProfile are audited."
        )
    efficiency = _real_value(profile.efficiency, f"{label} phase efficiency")
    if efficiency != 1:
        raise ValueError(f"{label}: lossless phase screens require unit efficiency.")


def _profile_phase(
    profile: ConstantPhaseProfile | RadialPhaseProfile,
    x: BEArray,
    y: BEArray,
    wavelength_um: float,
    data: BEArray,
    label: str,
) -> BEArray:
    """Evaluate a read-only native profile view in field coordinates and units."""
    view = copy(profile)
    if isinstance(view, ConstantPhaseProfile):
        view.phase = _field_parameter(view.phase, data, f"{label} constant phase")
    else:
        view.coefficients = [
            _field_parameter(c, data, f"{label} radial coefficient")
            for c in view.coefficients
        ]

    bits = (
        data.real.element_size() * 8
        if is_torch_tensor(data)
        else data.real.dtype.itemsize * 8
    )
    precision_matches = be.get_precision() == bits
    device_matches = not is_torch_tensor(data) or str(data.device) == str(
        be.get_device()
    )
    if precision_matches and device_matches:
        phase = view.get_phase(x, y, wavelength_um)
    else:
        # Native *_like constructors use backend-default dtype/device, not
        # those of x/y. These two wavelength-independent analytic profiles have
        # exact equivalents that avoid downcasting or moving a sampled grid.
        phase = x * 0
        if type(view) is ConstantPhaseProfile:
            phase = phase + view.phase
        else:
            r2 = x**2 + y**2
            for power, coefficient in enumerate(view.coefficients, start=1):
                phase = phase + coefficient * r2**power
    return _cast_real_like(phase, data)


class ScalarOpticalTrain:
    """Read-only phase-screen view of a centered, lossless sequential train.

    Prefer :meth:`from_optic`. Selected surfaces remain live and are
    revalidated at each propagation. See :doc:`/examples/scalar_optical_train`
    for the supported prescription, phase convention, and sampling limits.

    Args:
        surfaces: Consecutive native surfaces in forward order, excluding object.
        start_surface: Original index of the first selected surface (at least 1).
    """

    def __init__(
        self,
        surfaces: tuple[Surface, ...],
        start_surface: int = 1,
    ) -> None:
        if (
            not isinstance(start_surface, Integral)
            or isinstance(start_surface, bool)
            or start_surface < 1
        ):
            raise ValueError("start_surface must be a positive surface index.")
        self._surfaces = tuple(surfaces)
        self.start_surface = start_surface
        self.end_surface = start_surface + len(self._surfaces) - 1
        self._backend = be.get_backend()
        self._validate_structure()

    @classmethod
    def from_optic(
        cls,
        optic: Optic,
        start_surface: int = 1,
        end_surface: int | None = None,
    ) -> ScalarOpticalTrain:
        """Select an inclusive range, excluding the object at index zero.

        Args:
            optic: Sequential Optiland optic with a native surface group.
            start_surface: First included surface index. Defaults to 1.
            end_surface: Last included surface index, or the last listed surface.

        Returns:
            ScalarOpticalTrain: Validated read-only view of the selected train.

        Raises:
            ValueError: If indices or selected surface physics are unsupported.
            TypeError: If the input is not an Optiland optic.
        """
        from optiland.optic import Optic

        if not isinstance(optic, Optic):
            raise TypeError("optic must be an Optiland Optic.")
        surfaces = tuple(optic.surfaces)
        end_surface = len(surfaces) - 1 if end_surface is None else end_surface
        if (
            not isinstance(start_surface, Integral)
            or isinstance(start_surface, bool)
            or not isinstance(end_surface, Integral)
            or isinstance(end_surface, bool)
            or not 1 <= start_surface <= end_surface < len(surfaces)
        ):
            raise ValueError(
                "require 1 <= start_surface <= end_surface < surface count."
            )
        return cls(
            surfaces[start_surface : end_surface + 1],
            int(start_surface),
        )

    def _validate_structure(self) -> None:
        if be.get_backend() != self._backend:
            raise RuntimeError(
                "the active backend changed after this train was created"
            )
        if not self._surfaces:
            raise ValueError("the train must contain at least one surface.")
        previous_z = None
        for offset, surface in enumerate(self._surfaces):
            label = f"surface {self.start_surface + offset}"
            if type(surface) not in (Surface, ImageSurface):
                raise ValueError(f"{label}: unsupported surface type.")
            if offset and surface.previous_surface is not self._surfaces[offset - 1]:
                raise ValueError(
                    f"{label}: nonsequential material links are unsupported."
                )
            geometry = surface.geometry
            if type(geometry) not in (Plane, StandardGeometry, EvenAsphere):
                raise ValueError(
                    f"{label}: unsupported geometry {type(geometry).__name__}."
                )
            cs = geometry.cs
            if type(cs) is not CoordinateSystem or cs.reference_cs is not None:
                raise ValueError(
                    f"{label}: reference coordinate systems are unsupported."
                )
            for name in ("x", "y", "rx", "ry", "rz"):
                if _real_value(getattr(cs, name), f"{label} {name}") != 0:
                    raise ValueError(
                        f"{label}: tilted/decentered/rotated surfaces are unsupported."
                    )
            z = _real_value(cs.z, f"{label} vertex z")
            if previous_z is not None and z < previous_z:
                raise ValueError(
                    f"{label}: negative vertex gaps/folded trains are unsupported."
                )
            previous_z = z
            if isinstance(geometry, (StandardGeometry, EvenAsphere)):
                radius = _real_value(
                    geometry.radius, f"{label} radius", allow_infinite=True
                )
                if radius == 0:
                    raise ValueError(f"{label}: radius must be nonzero.")
                _real_value(geometry.k, f"{label} conic constant")
            if type(geometry) is EvenAsphere:
                _validate_coefficients(geometry.coefficients, f"{label} coefficient")
            if type(surface) is ImageSurface and type(geometry) is not Plane:
                raise ValueError(f"{label}: ImageSurface must be a planar marker.")
            model = surface.interaction_model
            if type(model) not in (
                RefractiveReflectiveModel,
                ThinLensInteractionModel,
                PhaseInteractionModel,
            ):
                raise ValueError(f"{label}: unsupported interaction/phase profile.")
            if model.is_reflective:
                raise ValueError(f"{label}: reflective surfaces are unsupported.")
            if model.coating is not None or model.bsdf is not None:
                raise ValueError(f"{label}: coatings and scattering are unsupported.")
            if type(model) in (ThinLensInteractionModel, PhaseInteractionModel):
                if type(geometry) is not Plane or type(surface) is ImageSurface:
                    raise ValueError(
                        f"{label}: thin-lens/phase interactions require a native "
                        "planar non-image surface."
                    )
                if type(model) is ThinLensInteractionModel:
                    focal_length = _real_value(
                        model.f, f"{label} lens f", allow_infinite=True
                    )
                    if focal_length == 0:
                        raise ValueError(f"{label}: lens f must be nonzero.")
                else:
                    _validate_profile(model.phase_profile, label)
            for material in (surface.material_pre, surface.material_post):
                if (
                    not isinstance(material, BaseMaterial)
                    or type(material.propagation_model) is not HomogeneousPropagation
                ):
                    raise ValueError(
                        f"{label}: only homogeneous materials are supported (no GRIN)."
                    )
            _validate_aperture(surface.aperture, label)

    def propagate(self, field: ScalarField[BEArrayT]) -> ScalarField[BEArrayT]:
        """Apply all screens and outgoing-medium vertex-gap propagation.

        All screens and gaps are validated before the first FFT. Sag is
        evaluated only at transmitted coordinates (or the axis for blocked samples).

        Args:
            field: Arbitrary complex field immediately before the start vertex,
                using millimeters and the incident material's refractive index.

        Returns:
            ScalarField: New field immediately after the end vertex on the same
            grid, with the outgoing refractive index.

        Raises:
            ValueError: If the field medium or any selected physics is invalid.
            TypeError: If ``field`` is not a native centered ScalarField.
            RuntimeError: If the active backend changed.
        """
        if type(field) is not ScalarField:
            raise TypeError("field must be a native centered ScalarField.")
        field._ensure_active_backend()
        if not bool(be.all(be.isfinite(field.data))):
            raise ValueError("field data must be finite (no NaN or Inf).")
        self._validate_structure()
        x, y = field.coordinates()
        x_grid, y_grid = be.meshgrid(x, y)
        wavelength_um = field.wavelength * 1000
        wave_number = 2 * be.pi / field.wavelength
        screens = []
        indices = {}
        for offset, surface in enumerate(self._surfaces):
            label = f"surface {self.start_surface + offset}"
            media = []
            for material in (surface.material_pre, surface.material_post):
                if id(material) not in indices:
                    indices[id(material)] = _index(material, wavelength_um, label)
                media.append(indices[id(material)])
            n_before, n_after = media
            if offset == 0 and not math.isclose(
                field.refractive_index, n_before, rel_tol=1e-7, abs_tol=1e-12
            ):
                raise ValueError(
                    "field refractive_index does not match the incident material."
                )
            if type(surface) is ImageSurface and n_before != n_after:
                raise ValueError(f"{label}: ImageSurface cannot change the index.")
            label = f"{label} field-precision"
            aperture = surface.aperture
            if aperture is None:
                mask = x_grid == x_grid
            else:
                aperture = copy(aperture)
                for name, value in vars(aperture).items():
                    value = _field_parameter(
                        value, field.data, f"{label} aperture {name}"
                    )
                    setattr(aperture, name, value)
                _validate_aperture(aperture, label)
                mask = aperture.contains(x_grid, y_grid)
            geometry = copy(surface.geometry)
            if isinstance(geometry, (StandardGeometry, EvenAsphere)):
                radius = _real_value(
                    geometry.radius, f"{label} radius", allow_infinite=True
                )
                if math.isinf(radius):
                    # Constant flat-base parameters avoid inf*0 in Torch backward.
                    geometry.radius, geometry.k = math.inf, 0.0
                else:
                    geometry.radius = _field_parameter(
                        geometry.radius, field.data, f"{label} radius", nonzero=True
                    )
                    geometry.k = _field_parameter(
                        geometry.k, field.data, f"{label} conic"
                    )
            if type(geometry) is EvenAsphere:
                geometry.coefficients = [
                    _field_parameter(c, field.data, f"{label} asphere coefficient")
                    for c in geometry.coefficients
                ]
            x_sample = be.where(mask, x_grid, 0.0)
            y_sample = be.where(mask, y_grid, 0.0)
            sag = geometry.sag(x_sample, y_sample)
            # Some native geometries create arrays in backend-default precision
            # (notably Plane.zeros_like), rather than the field's precision.
            sag = _cast_real_like(sag, field.data)
            if not bool(be.all(be.isfinite(sag))):
                raise ValueError(f"{label}: sag is not finite on the transmitted grid.")
            phase = wave_number * (n_before - n_after) * sag
            model = surface.interaction_model
            if type(model) is ThinLensInteractionModel:
                if math.isfinite(
                    _real_value(model.f, f"{label} lens f", allow_infinite=True)
                ):
                    f = _field_parameter(
                        model.f, field.data, f"{label} lens f", nonzero=True
                    )
                    phase = (
                        phase
                        - be.pi / field.wavelength * (x_sample**2 + y_sample**2) / f
                    )
            elif type(model) is PhaseInteractionModel:
                phase = phase + _profile_phase(
                    model.phase_profile,
                    x_sample,
                    y_sample,
                    wavelength_um,
                    field.data,
                    label,
                )
            if not bool(be.all(be.isfinite(phase))):
                raise ValueError(f"{label}: screen phase is not finite.")
            screen = be.where(mask, be.exp(1j * phase), 0.0)
            gap = None
            if offset < len(self._surfaces) - 1:
                z_next = self._surfaces[offset + 1].geometry.cs.z
                # Subtract in source precision, and retain that precision for
                # the ASM carrier phase even when the sampled field is complex64.
                gap = z_next - surface.geometry.cs.z
                if is_torch_tensor(gap):
                    gap = gap.to(device=field.data.device).reshape(())
                elif isinstance(gap, be.ndarray):
                    gap = gap.reshape(())
                if _real_value(gap, f"{label} outgoing vertex gap") < 0:
                    raise ValueError(
                        f"{label}: outgoing vertex gap must be nonnegative."
                    )
            screens.append((screen, n_after, gap))

        result = field
        for screen, n_after, gap in screens:
            result = ScalarField(
                result.data * screen,
                dx=field.dx,
                dy=field.dy,
                wavelength=field.wavelength,
                refractive_index=n_after,
            )
            if gap is not None:
                if _real_value(gap, "vertex gap") != 0:
                    result = result.propagate(gap)
                elif getattr(gap, "requires_grad", False):
                    result = result.propagate(gap, evanescent="decay")
        return result
