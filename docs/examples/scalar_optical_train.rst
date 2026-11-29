Centered scalar optical trains
==============================

:class:`~optiland.physical_optics.ScalarOpticalTrain` applies phase screens
at surface vertices and uses angular-spectrum propagation between them.
Supply a native, centered :class:`~optiland.physical_optics.ScalarField`;
the train does not synthesize a field from rays or resample its grid.

For a thin lens followed by an air gap::

   from optiland.optic import Optic
   from optiland.physical_optics import ScalarOpticalTrain, gaussian_field

   optic = Optic()
   optic.surfaces.add(index=0, thickness=float("inf"))
   optic.surfaces.add(index=1, z=0, surface_type="paraxial", f=50)
   optic.surfaces.add(index=2, z=50, surface_type="plane")
   field = gaussian_field((256, 256), dx=0.004, wavelength=0.0005,
                          waist_radius=0.1)
   output = ScalarOpticalTrain.from_optic(optic).propagate(field)

``start_surface`` and ``end_surface`` select an inclusive range, excluding
object index zero. The field starts just before the first selected vertex and
ends just after the last. Only intervening vertex gaps propagate, regardless
of the object distance or the final surface's trailing thickness. An
``ImageSurface`` must be planar and cannot change the medium.

Use millimeters for field spacing, vacuum wavelength, and prescription
lengths. Material and phase-profile calls receive vacuum wavelength in
micrometers. Each refractive surface of sag :math:`s` adds the phase
:math:`(2\pi/\lambda)(n_\mathrm{before}-n_\mathrm{after})s`, consistent
with forward propagation as :math:`\exp(+ikz)`. This is a paraxial screen
approximation, not propagation to the curved interface itself. A native
planar thin lens adds :math:`-\pi(x^2+y^2)/(\lambda f)`; the reduced focal
parameter :math:`f` gives a collimated-beam focal distance of
:math:`n_\mathrm{after} f` in the outgoing medium.

Use coaxial native planes, conics or even aspheres with homogeneous materials
having positive real index and exactly zero extinction at the field wavelength.
Of the phase profiles, only planar native constant and radial profiles with
unit efficiency are supported; their phase is already in radians. The train
rejects reflections, coatings, scattering, non-coaxial frames, unsupported
surface types and negative gaps. It does not model Fresnel transmission,
polarization, material absorption or radiometric calibration.

Interfaces do not rescale the field amplitude. Only explicit radial,
rectangular or elliptical ``surface.aperture`` masks clip it;
``Optic.aperture`` controls ray sampling and does not mask the field.
Nonzero gaps discard evanescent components, while zero gaps preserve them.
Resolve the phase and aperture edges and check convergence in pitch and window
size, since propagation uses a periodic FFT grid.

The train retains references to the selected surfaces and revalidates edits
before propagation. Field and supported geometry gradients are preserved on
PyTorch. Refractive indices and infinite-radius conic bases are scalar metadata,
not differentiable parameters. Custom material callbacks must not mutate
shared state during index or extinction lookup.