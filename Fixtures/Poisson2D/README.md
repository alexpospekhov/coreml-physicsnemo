# v2.0 pointwise PDE conformance

The manufactured field on the unit square is u(x,y) = a(x³ + xy) + by². The PDE residual is u_xx + u_yy − 6x − 2. On the sampled Dirichlet edges the target is x³ + xy + y². On x=1 the outward Neumann target is 3+y. At (a,b)=(1,1) all three residuals vanish. Four interior sites, four Dirichlet sites and three Neumann sites are literal values in reference.json. Each constraint contributes its own mean squared error with weight one.

The Python reference defines a PhysicsNeMo 2.1.1 PDE and uses PhysicsInformer with its autodiff backend. It checks residuals, first/second/mixed derivatives, boundary values and parameter-loss gradients against independent analytic expressions before any comparison to Swift. Training is bounded to two updates of two FP32 coefficients, learning rate 0.01 and SGD momentum 0.5; step two restores in a separate process. The exact-solution control uses learning rate zero. The fixture freezes atol 2e-6 and rtol 2e-5.

The external PDEClient links PhysicsNeMoTraining. PointwiseEquations resolves named fields and nested spatial derivative dependencies to MLX functions. Field callbacks must be independent across sites for its pointwise derivative convention. The harness loads a saved checkpoint in a new process, compares every emitted quantity to the fixture, and replays the second step to check reproducibility. Finite difference, spectral, meshless and least-squares modes require separate comparisons.

```sh
"$PY" Tools/poisson_reference.py --check
python3 Tools/check_pde_client.py /path/to/PDEClient /tmp/poisson-comparison.json
```

Build the PDEClient scheme in Examples/PhysicsInformedClient for arm64 macOS. The client takes points and checkpoint files separately. Its step and evaluate modes return the measured fields, loss and parameter gradients on stdout and save the resulting checkpoint at the requested destination. [Swift observations](../../Docs/Compatibility/POISSON_TRAINING.json) · [NVIDIA implementation](https://github.com/NVIDIA/physicsnemo/blob/v2.1.1/physicsnemo/sym/eq/phy_informer.py)
