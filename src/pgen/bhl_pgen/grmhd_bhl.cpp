//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file grmhd_bhl.cpp
//! \brief Problem generator: Bondi-Hoyle-Lyttleton wind onto a Kerr BH.
//!        Uniform medium streams past the BH along +x at physical speed v_inf
//!        (input as 'v_wind' in units of c).  Injection on the -x face
//!        (inner_x1); other 5 faces outflow.  Asymptotic B-field is uniform
//!        along +y (perpendicular to both the wind and the spin axis +z),
//!        i.e. theta_B = 90 deg in the convention of Kim & Most 2025
//!        (Phys. Rev. D 111, 083025), Eq. 21.
//!
//! Inputs (all physical, units of c=1, code rho_unit):
//!    rho0        : asymptotic rest-mass density rho_inf
//!    v_wind      : asymptotic wind speed v_inf/c (NOT uu^x; see below)
//!    t0          : pressure-per-density p/rho
//!    beta_target : asymptotic plasma-beta beta_inf = 2 p_gas / b^2  (comoving)
//!
//! Initial state (Cartesian Kerr-Schild):
//!    rho      = rho0                                       outside excision
//!    p        = rho0 * t0                                  (uniform T = t0)
//!    uu^i     = (gamma_inf * v_inf, 0, 0)                  outside excision
//!               (the relativistic normal-frame velocity; reduces to v_inf
//!                in the non-rel limit but includes the gamma factor)
//!    uu^i     = (0, 0, 0)                                  inside excision
//!    A_x      = b0 * x3 until smooth curve to zero across x_wall - dx_ramp --> x_wall
//!    A_y = A_z = 0
//!
//! B-field amplitude b0 (coordinate-frame B^y) is set from beta_inf using the
//! relativistic formula for B perpendicular to v:
//!    b0 = sqrt(2 * p_gas / (beta_target * (1 - v_inf^2))),   p_gas = rho0*t0
//! (GAS plasma-beta; radiation is NOT in this balance, so beta_target = realized beta).
//! The (1 - v_inf^2) factor accounts for b^2_comoving = B^2 (1 - v_inf^2) when
//! B is perpendicular to the bulk velocity, so beta_inf = p_gas / (b^2/2) is the
//! comoving plasma-beta (matches K&M Eq. 22-23).
//!
//! Boundaries:
//!    inner_x1 (-x face): INJECTION.  Dirichlet on hydro (rho0, p0, uu^x=gamma_inf*v_inf),
//!                       face-centered B pinned to (0, b0, 0), thermal radiation
//!                       at t0 boosted with the wind (formula identical to IC).
//!    other 5 faces:     zero-gradient outflow for hydro/B (primitives copied
//!                       from innermost active cell; face B copied).
//!
//! 
//!
//! Inside the horizon: primitives replaced by excision floors (dexcise, pexcise).
//!
//! Adapted from xin_bhl_xy_rad_corrected.cpp

#include <stdio.h>
#include <math.h>

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

#include <algorithm>  // max(), max_element(), min(), min_element()
#include <iomanip>
#include <iostream>   // endl
#include <limits>     // numeric_limits::max()
#include <memory>
#include <sstream>    // stringstream
#include <string>     // c_str(), string
#include <vector>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cartesian_ks.hpp"
#include "coordinates/cell_locations.hpp"
#include "eos/eos.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "geodesic-grid/spherical_grid.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "radiation/radiation.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"

// prototypes for functions used internally to this pgen
namespace {
KOKKOS_INLINE_FUNCTION
static void GetBoyerLindquistCoordinates(struct bhl_pgen pgen,
                                         Real x1, Real x2, Real x3,
                                         Real *pr, Real *ptheta, Real *pphi);

KOKKOS_INLINE_FUNCTION
Real A1(struct bhl_pgen pgen, Real x1, Real x2, Real x3);
KOKKOS_INLINE_FUNCTION
Real A2(struct bhl_pgen pgen, Real x1, Real x2, Real x3);
KOKKOS_INLINE_FUNCTION
Real A3(struct bhl_pgen pgen, Real x1, Real x2, Real x3);

// Parameters for the BHL-wind setup (wind along +x, B along +y)
struct bhl_pgen {
  // Spacetime / excision / EOS
  Real spin;            // black hole spin a/M
  Real dexcise;         // density floor inside excision radius
  Real pexcise;         // pressure floor inside excision radius
  Real gamma_adi;       // ideal-gas adiabatic index
  Real arad;            // radiation constant (only if radiation enabled)

  // Upstream-wind state (uniform far from BH):
  //   rho = rho0,  p = rho0*t0,  uu^i = (uu_wind, 0, 0)
  // where uu_wind = gamma_inf * v_inf is the relativistic normal-frame velocity.
  Real rho0;            // uniform background rest-mass density
  Real t0;              // p/rho ("temperature"); set directly
  Real v_inf;           // physical asymptotic wind speed v_inf/c (input "v_wind")
  Real uu_wind;         // normal-frame primitive velocity uu^x = gamma_inf * v_inf

  // Uniform horizontal magnetic field B = b0 * y_hat (theta_B=90 deg).
  // Coordinate-frame B^y from A_x = b0*x3 (curl gives B^y = b0).
  // Comoving b^2 = b0^2 * (1 - v_inf^2) for B perp v.
  // b0 set from beta_target using the relativistic formula (see file header).
  Real b0;              // coordinate-frame horizontal field amplitude

  // B-field is uniform for x < x_wall - dx_ramp, decays smoothly (cosine ramp)
  // to zero over x_wall - dx_ramp < x < x_wall, and is zero for x > x_wall.
  Real x_wall;
  Real dx_ramp;         // width of the B-field ramp
};

  bhl_pgen bhl;

} // namespace

// Prototypes for user-defined BCs and history functions
void WindBCs(Mesh *pm);
void WindFluxes(HistoryData *pdata, Mesh *pm);

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::UserProblem()
//! \brief BHL wind onto a Kerr BH along +x.  Optional uniform horizontal B-field (+y).

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (!pmbp->pcoord->is_general_relativistic &&
      !pmbp->pcoord->is_dynamical_relativistic) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Problem can only be run when GR defined in <coord> block"
              << std::endl;
    exit(EXIT_FAILURE);
  }

  // User boundary function
  user_bcs_func = WindBCs;

  // capture variables for kernel
  auto &indcs = pmy_mesh_->mb_indcs;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int ie = indcs.ie, je = indcs.je, ke = indcs.ke;
  int nmb = pmbp->nmb_thispack;
  auto &coord = pmbp->pcoord->coord_data;

  // Extract BH parameters
  bhl.spin = coord.bh_spin;
  const Real r_excise = coord.rexcise;
  const bool is_radiation_enabled = (pmbp->prad != nullptr);

  // Spherical Grid for user-defined history
  auto &grids = spherical_grids;
  const Real rflux = (is_radiation_enabled) ? ceil(r_excise + 1.0) : 1.0 + sqrt(1.0 - SQR(bhl.spin));
  grids.push_back(std::make_unique<SphericalGrid>(pmbp, 40, rflux));
  grids.push_back(std::make_unique<SphericalGrid>(pmbp, 40, 3.0));
  grids.push_back(std::make_unique<SphericalGrid>(pmbp, 40, 12.0));
  grids.push_back(std::make_unique<SphericalGrid>(pmbp, 40, 48.0));
  user_hist_func = WindFluxes;

  // Select either Hydro or MHD
  DvceArray5D<Real> u0_, w0_;
  if (pmbp->phydro != nullptr) {
    u0_ = pmbp->phydro->u0;
    w0_ = pmbp->phydro->w0;
  } else if (pmbp->pmhd != nullptr) {
    u0_ = pmbp->pmhd->u0;
    w0_ = pmbp->pmhd->w0;
  }

  // Extract radiation parameters if enabled
  int nangles_;
  DualArray2D<Real> nh_c_;
  DvceArray6D<Real> norm_to_tet_, tet_c_, tetcov_c_;
  DvceArray5D<Real> i0_;
  if (is_radiation_enabled) {
    nangles_ = pmbp->prad->prgeo->nangles;
    nh_c_ = pmbp->prad->nh_c;
    norm_to_tet_ = pmbp->prad->norm_to_tet;
    tet_c_ = pmbp->prad->tet_c;
    tetcov_c_ = pmbp->prad->tetcov_c;
    i0_ = pmbp->prad->i0;
  }

  // Get ideal gas EOS data
  if (pmbp->phydro != nullptr) {
    bhl.gamma_adi = pmbp->phydro->peos->eos_data.gamma;
  } else if (pmbp->pmhd != nullptr) {
    bhl.gamma_adi = pmbp->pmhd->peos->eos_data.gamma;
  }
  Real gm1 = bhl.gamma_adi - 1.0;

  // Get Radiation constant (if radiation enabled)
  if (pmbp->prad != nullptr) {
    bhl.arad = pmbp->prad->arad;
  }

  // Read BHL IC parameters from input file.
  // Inputs interpreted as PHYSICAL quantities (paper / K&M 2025 convention):
  //   rho0   = rho_inf (rest-mass density)
  //   v_wind = v_inf/c (physical wind speed; internal uu^x = gamma_inf * v_inf)
  //   t0     = p/rho
  bhl.rho0   = pin->GetReal("problem", "rho0");
  bhl.t0     = pin->GetReal("problem", "t0");
  bhl.v_inf  = pin->GetReal("problem", "v_wind");
  Real x_wall_input = pin->GetOrAddReal("problem", "x_wall", -10.0);

  // Snap x_wall to the nearest base-level cell face to avoid
  // inter-refinement-level discontinuities in the plasma wall.
  Real x1min_mesh = pin->GetReal("mesh", "x1min");
  Real x1max_mesh = pin->GetReal("mesh", "x1max");
  int  nx1_mesh   = pin->GetInteger("mesh", "nx1");
  Real dx1_base   = (x1max_mesh - x1min_mesh) / nx1_mesh;
  Real n_snap     = round((x_wall_input - x1min_mesh) / dx1_base);
  bhl.x_wall      = x1min_mesh + n_snap * dx1_base;

  // Enforce x_wall < -2 to stay safely outside the horizon.
  // If snapping moved it to x >= -2, walk one face inward at a time.
  while (bhl.x_wall >= -2.0) {
      n_snap    -= 1.0;
      bhl.x_wall = x1min_mesh + n_snap * dx1_base;
  }

  // B-field ramp width: an integer number of root-level cells, so both ramp ends
  // (x_wall - dx_ramp and x_wall) lie on faces shared by every refinement level.
  int n_ramp = pin->GetOrAddInteger("problem", "n_ramp", 4);
  bhl.dx_ramp = n_ramp * dx1_base;
  if (bhl.x_wall - bhl.dx_ramp <= x1min_mesh) {
    std::cout << "### WARNING: B-field ramp starts at x = " << bhl.x_wall - bhl.dx_ramp
              << ", at or outside x1min = " << x1min_mesh
              << "; injected B will not match the ramped field at the -x face." << std::endl;
  }

  if (fabs(bhl.x_wall - x_wall_input) > 1e-10) {
      std::cout << "### WARNING: x_wall adjusted from "
                << x_wall_input << " to " << bhl.x_wall
                << " to align with base-level cell face and satisfy x_wall < -2."
                << std::endl;
  }
  
  
  if (bhl.v_inf <= -1.0 || bhl.v_inf >= 1.0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "v_wind (= v_inf/c) must be in (-1, 1); got " << bhl.v_inf << std::endl;
    exit(EXIT_FAILURE);
  }
  Real gamma_inf = 1.0 / sqrt(1.0 - bhl.v_inf * bhl.v_inf);
  bhl.uu_wind = gamma_inf * bhl.v_inf;     // relativistic normal-frame velocity

  // excision parameters
  bhl.dexcise = coord.dexcise;
  bhl.pexcise = coord.pexcise;

  // Asymptotic horizontal field amplitude b0 (coordinate-frame B^y) from
  // beta_target.  MUST be computed here, BEFORE the restart return: WindBCs
  // reads bhl.b0 (as by_inj) to inject the field and runs on restart too, so
  // if this lived only in the IC block below it would be 0 after a restart
  // (-> zero field injected, growing field-free cavity at the inflow).
  if (pmbp->pmhd != nullptr) {
    Real beta_target = pin->GetOrAddReal("problem", "beta_target", 100.0);
    // GAS (comoving) plasma-beta: beta_inf = 2 p_gas / b^2_comoving, with
    // b^2_comoving = B^2 (1 - v_inf^2) for B perp v  ->  b0 = sqrt(2*p_gas/(beta*(1-v^2))).
    // Radiation is intentionally NOT in this balance (for a total-pressure beta, add
    // the radiation PRESSURE bhl.arad*SQR(SQR(bhl.t0))/3.0 -- NOTE the /3: arad*T^4 is
    // the radiation ENERGY density, the pressure is one third of it).
    Real p_gas = bhl.rho0*bhl.t0;
    Real one_m_v2 = 1.0 - bhl.v_inf * bhl.v_inf;
    bhl.b0 = sqrt(2.0 * p_gas / (beta_target * one_m_v2));
  }

  // Return on restart AFTER the params above: the reservoir BC and history
  // function run on restart too and read this struct, so it must be populated
  // (else the BC pins all boundary ghosts to vacuum -> global NaN).
  if (restart) return;

  // initialize primitive variables for new run ---------------------------------------
  //   uniform: rho = rho0, p = rho0*t0, uu^i = (gamma_inf*v_inf, 0, 0) outside excision
  //   excision: rho = dexcise, p = pexcise, uu^i = 0
  //   uniform B_z via vector potential until x_wall - dx_ramp where it curves smoothly to zero at x_wall

  auto trs = bhl;
  auto &size = pmbp->pmb->mb_size;

  par_for("pgen_bhl_ic", DevExeSpace(), 0,nmb-1, ks,ke, js,je, is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

    Real &dx1 = size.d_view(m).dx1;
    Real &dx2 = size.d_view(m).dx2;
    Real &dx3 = size.d_view(m).dx3;

    // Extract metric and inverse (needed for radiation intensity step)
    Real glower[4][4], gupper[4][4];
    ComputeMetricAndInverse(x1v, x2v, x3v, coord.is_minkowski, coord.bh_spin,
                            glower, gupper);

    // Excision check: use the cell corner farthest from origin so that cells
    // with only a tiny tip inside the horizon are NOT excised.
    Real r_excise, theta_excise, phi_excise;
    GetBoyerLindquistCoordinates(trs, x1v + copysign(0.5*dx1, x1v),
                                      x2v + copysign(0.5*dx2, x2v),
                                      x3v + copysign(0.5*dx3, x3v),
                                      &r_excise, &theta_excise, &phi_excise);

    Real rho, pgas, urad = 0.0;
    Real uu1, uu2, uu3;
    if (r_excise > 1.0) {
      // Outside horizon: asymptotic-wind state everywhere; uu^x = gamma_inf * v_inf
      rho  = trs.rho0;
      pgas = rho * trs.t0;
      if (is_radiation_enabled) urad = trs.arad * SQR(SQR(trs.t0));
      uu1 = trs.uu_wind;  uu2 = 0.0;  uu3 = 0.0;
    } else {
      // Inside horizon: apply excision floors, zero velocity
      rho  = trs.dexcise;
      pgas = trs.pexcise;
      uu1 = 0.0;  uu2 = 0.0;  uu3 = 0.0;
    }

    // Write primitives
    w0_(m,IDN,k,j,i) = rho;
    w0_(m,IEN,k,j,i) = pgas / gm1;
    w0_(m,IVX,k,j,i) = uu1;
    w0_(m,IVY,k,j,i) = uu2;
    w0_(m,IVZ,k,j,i) = uu3;

    // Coordinate-frame specific intensity (if radiation enabled)
    if (is_radiation_enabled) {
      Real q = glower[1][1]*uu1*uu1 + 2.0*glower[1][2]*uu1*uu2 + 2.0*glower[1][3]*uu1*uu3
             + glower[2][2]*uu2*uu2 + 2.0*glower[2][3]*uu2*uu3
             + glower[3][3]*uu3*uu3;
      Real uu0 = sqrt(1.0 + q);
      Real u_tet_[4];
      u_tet_[0] = (norm_to_tet_(m,0,0,k,j,i)*uu0 + norm_to_tet_(m,0,1,k,j,i)*uu1 +
                   norm_to_tet_(m,0,2,k,j,i)*uu2 + norm_to_tet_(m,0,3,k,j,i)*uu3);
      u_tet_[1] = (norm_to_tet_(m,1,0,k,j,i)*uu0 + norm_to_tet_(m,1,1,k,j,i)*uu1 +
                   norm_to_tet_(m,1,2,k,j,i)*uu2 + norm_to_tet_(m,1,3,k,j,i)*uu3);
      u_tet_[2] = (norm_to_tet_(m,2,0,k,j,i)*uu0 + norm_to_tet_(m,2,1,k,j,i)*uu1 +
                   norm_to_tet_(m,2,2,k,j,i)*uu2 + norm_to_tet_(m,2,3,k,j,i)*uu3);
      u_tet_[3] = (norm_to_tet_(m,3,0,k,j,i)*uu0 + norm_to_tet_(m,3,1,k,j,i)*uu1 +
                   norm_to_tet_(m,3,2,k,j,i)*uu2 + norm_to_tet_(m,3,3,k,j,i)*uu3);

      for (int n=0; n<nangles_; ++n) {
        Real un_t = (u_tet_[1]*nh_c_.d_view(n,1) + u_tet_[2]*nh_c_.d_view(n,2) +
                     u_tet_[3]*nh_c_.d_view(n,3));
        Real n0_f = u_tet_[0]*nh_c_.d_view(n,0) - un_t;
        Real n0 = tet_c_(m,0,0,k,j,i); Real n_0 = 0.0;
        for (int d=0; d<4; ++d) {  n_0 += tetcov_c_(m,d,0,k,j,i)*nh_c_.d_view(n,d);  }
        i0_(m,n,k,j,i) = n0*n_0*(urad/(4.0*M_PI))/SQR(SQR(n0_f));
      }
    }
  });

  // initialize ADM variables -----------------------------------------
  if (pmbp->padm != nullptr) {
    pmbp->padm->SetADMVariables(pmbp);
  }

  // initialize magnetic fields ---------------------------------------
  if (pmbp->pmhd != nullptr) {
    // Uniform horizontal B = b0 * y_hat (coordinate-frame B^y).  bhl.b0 was
    // already computed above (before the restart return) from beta_target:
    //   comoving b^2 = b0^2 * (1 - v_inf^2)        (B perp to v)
    //   beta_inf = p_gas / (b^2/2)                 (K&M Eq. 22-23)
    //   =>  b0 = sqrt( 2 * p_gas / (beta_target * (1 - v_inf^2)) )

    // compute vector potential over all faces
    int ncells1 = indcs.nx1 + 2*(indcs.ng);
    int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
    DvceArray4D<Real> a1, a2, a3;
    Kokkos::realloc(a1, nmb,ncells3,ncells2,ncells1);
    Kokkos::realloc(a2, nmb,ncells3,ncells2,ncells1);
    Kokkos::realloc(a3, nmb,ncells3,ncells2,ncells1);

    auto &nghbr = pmbp->pmb->nghbr;
    auto &mblev = pmbp->pmb->mb_lev;
    auto trs = bhl;

    par_for("pgen_vector_potential", DevExeSpace(), 0,nmb-1,ks,ke+1,js,je+1,is,ie+1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real &x1min = size.d_view(m).x1min;
      Real &x1max = size.d_view(m).x1max;
      int nx1 = indcs.nx1;
      Real x1v = CellCenterX(i-is, nx1, x1min, x1max);
      Real x1f   = LeftEdgeX(i  -is, nx1, x1min, x1max);

      Real &x2min = size.d_view(m).x2min;
      Real &x2max = size.d_view(m).x2max;
      int nx2 = indcs.nx2;
      Real x2v = CellCenterX(j-js, nx2, x2min, x2max);
      Real x2f   = LeftEdgeX(j  -js, nx2, x2min, x2max);

      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      int nx3 = indcs.nx3;
      Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);
      Real x3f   = LeftEdgeX(k  -ks, nx3, x3min, x3max);

      Real dx1 = size.d_view(m).dx1;
      Real dx2 = size.d_view(m).dx2;
      Real dx3 = size.d_view(m).dx3;

      a1(m,k,j,i) = A1(trs, x1v, x2f, x3f);
      a2(m,k,j,i) = A2(trs, x1f, x2v, x3f);
      a3(m,k,j,i) = A3(trs, x1f, x2f, x3v);

      // When neighboring MeshBock is at finer level, compute vector potential as sum of
      // values at fine grid resolution.  This guarantees flux on shared fine/coarse
      // faces is identical.

      // Correct A1 at x2-faces, x3-faces, and x2x3-edges
      if ((nghbr.d_view(m,8 ).lev > mblev.d_view(m) && j==js) ||
          (nghbr.d_view(m,9 ).lev > mblev.d_view(m) && j==js) ||
          (nghbr.d_view(m,10).lev > mblev.d_view(m) && j==js) ||
          (nghbr.d_view(m,11).lev > mblev.d_view(m) && j==js) ||
          (nghbr.d_view(m,12).lev > mblev.d_view(m) && j==je+1) ||
          (nghbr.d_view(m,13).lev > mblev.d_view(m) && j==je+1) ||
          (nghbr.d_view(m,14).lev > mblev.d_view(m) && j==je+1) ||
          (nghbr.d_view(m,15).lev > mblev.d_view(m) && j==je+1) ||
          (nghbr.d_view(m,24).lev > mblev.d_view(m) && k==ks) ||
          (nghbr.d_view(m,25).lev > mblev.d_view(m) && k==ks) ||
          (nghbr.d_view(m,26).lev > mblev.d_view(m) && k==ks) ||
          (nghbr.d_view(m,27).lev > mblev.d_view(m) && k==ks) ||
          (nghbr.d_view(m,28).lev > mblev.d_view(m) && k==ke+1) ||
          (nghbr.d_view(m,29).lev > mblev.d_view(m) && k==ke+1) ||
          (nghbr.d_view(m,30).lev > mblev.d_view(m) && k==ke+1) ||
          (nghbr.d_view(m,31).lev > mblev.d_view(m) && k==ke+1) ||
          (nghbr.d_view(m,40).lev > mblev.d_view(m) && j==js && k==ks) ||
          (nghbr.d_view(m,41).lev > mblev.d_view(m) && j==js && k==ks) ||
          (nghbr.d_view(m,42).lev > mblev.d_view(m) && j==je+1 && k==ks) ||
          (nghbr.d_view(m,43).lev > mblev.d_view(m) && j==je+1 && k==ks) ||
          (nghbr.d_view(m,44).lev > mblev.d_view(m) && j==js && k==ke+1) ||
          (nghbr.d_view(m,45).lev > mblev.d_view(m) && j==js && k==ke+1) ||
          (nghbr.d_view(m,46).lev > mblev.d_view(m) && j==je+1 && k==ke+1) ||
          (nghbr.d_view(m,47).lev > mblev.d_view(m) && j==je+1 && k==ke+1)) {
        Real xl = x1v + 0.25*dx1;
        Real xr = x1v - 0.25*dx1;
        a1(m,k,j,i) = 0.5*(A1(trs, xl,x2f,x3f) + A1(trs, xr,x2f,x3f));
      }

      // Correct A2 at x1-faces, x3-faces, and x1x3-edges
      if ((nghbr.d_view(m,0 ).lev > mblev.d_view(m) && i==is) ||
          (nghbr.d_view(m,1 ).lev > mblev.d_view(m) && i==is) ||
          (nghbr.d_view(m,2 ).lev > mblev.d_view(m) && i==is) ||
          (nghbr.d_view(m,3 ).lev > mblev.d_view(m) && i==is) ||
          (nghbr.d_view(m,4 ).lev > mblev.d_view(m) && i==ie+1) ||
          (nghbr.d_view(m,5 ).lev > mblev.d_view(m) && i==ie+1) ||
          (nghbr.d_view(m,6 ).lev > mblev.d_view(m) && i==ie+1) ||
          (nghbr.d_view(m,7 ).lev > mblev.d_view(m) && i==ie+1) ||
          (nghbr.d_view(m,24).lev > mblev.d_view(m) && k==ks) ||
          (nghbr.d_view(m,25).lev > mblev.d_view(m) && k==ks) ||
          (nghbr.d_view(m,26).lev > mblev.d_view(m) && k==ks) ||
          (nghbr.d_view(m,27).lev > mblev.d_view(m) && k==ks) ||
          (nghbr.d_view(m,28).lev > mblev.d_view(m) && k==ke+1) ||
          (nghbr.d_view(m,29).lev > mblev.d_view(m) && k==ke+1) ||
          (nghbr.d_view(m,30).lev > mblev.d_view(m) && k==ke+1) ||
          (nghbr.d_view(m,31).lev > mblev.d_view(m) && k==ke+1) ||
          (nghbr.d_view(m,32).lev > mblev.d_view(m) && i==is && k==ks) ||
          (nghbr.d_view(m,33).lev > mblev.d_view(m) && i==is && k==ks) ||
          (nghbr.d_view(m,34).lev > mblev.d_view(m) && i==ie+1 && k==ks) ||
          (nghbr.d_view(m,35).lev > mblev.d_view(m) && i==ie+1 && k==ks) ||
          (nghbr.d_view(m,36).lev > mblev.d_view(m) && i==is && k==ke+1) ||
          (nghbr.d_view(m,37).lev > mblev.d_view(m) && i==is && k==ke+1) ||
          (nghbr.d_view(m,38).lev > mblev.d_view(m) && i==ie+1 && k==ke+1) ||
          (nghbr.d_view(m,39).lev > mblev.d_view(m) && i==ie+1 && k==ke+1)) {
        Real xl = x2v + 0.25*dx2;
        Real xr = x2v - 0.25*dx2;
        a2(m,k,j,i) = 0.5*(A2(trs, x1f,xl,x3f) + A2(trs, x1f,xr,x3f));
      }

      // Correct A3 at x1-faces, x2-faces, and x1x2-edges
      if ((nghbr.d_view(m,0 ).lev > mblev.d_view(m) && i==is) ||
          (nghbr.d_view(m,1 ).lev > mblev.d_view(m) && i==is) ||
          (nghbr.d_view(m,2 ).lev > mblev.d_view(m) && i==is) ||
          (nghbr.d_view(m,3 ).lev > mblev.d_view(m) && i==is) ||
          (nghbr.d_view(m,4 ).lev > mblev.d_view(m) && i==ie+1) ||
          (nghbr.d_view(m,5 ).lev > mblev.d_view(m) && i==ie+1) ||
          (nghbr.d_view(m,6 ).lev > mblev.d_view(m) && i==ie+1) ||
          (nghbr.d_view(m,7 ).lev > mblev.d_view(m) && i==ie+1) ||
          (nghbr.d_view(m,8 ).lev > mblev.d_view(m) && j==js) ||
          (nghbr.d_view(m,9 ).lev > mblev.d_view(m) && j==js) ||
          (nghbr.d_view(m,10).lev > mblev.d_view(m) && j==js) ||
          (nghbr.d_view(m,11).lev > mblev.d_view(m) && j==js) ||
          (nghbr.d_view(m,12).lev > mblev.d_view(m) && j==je+1) ||
          (nghbr.d_view(m,13).lev > mblev.d_view(m) && j==je+1) ||
          (nghbr.d_view(m,14).lev > mblev.d_view(m) && j==je+1) ||
          (nghbr.d_view(m,15).lev > mblev.d_view(m) && j==je+1) ||
          (nghbr.d_view(m,16).lev > mblev.d_view(m) && i==is && j==js) ||
          (nghbr.d_view(m,17).lev > mblev.d_view(m) && i==is && j==js) ||
          (nghbr.d_view(m,18).lev > mblev.d_view(m) && i==ie+1 && j==js) ||
          (nghbr.d_view(m,19).lev > mblev.d_view(m) && i==ie+1 && j==js) ||
          (nghbr.d_view(m,20).lev > mblev.d_view(m) && i==is && j==je+1) ||
          (nghbr.d_view(m,21).lev > mblev.d_view(m) && i==is && j==je+1) ||
          (nghbr.d_view(m,22).lev > mblev.d_view(m) && i==ie+1 && j==je+1) ||
          (nghbr.d_view(m,23).lev > mblev.d_view(m) && i==ie+1 && j==je+1)) {
        Real xl = x3v + 0.25*dx3;
        Real xr = x3v - 0.25*dx3;
        a3(m,k,j,i) = 0.5*(A3(trs, x1f,x2f,xl) + A3(trs, x1f,x2f,xr));
      }
    });

    auto &b0 = pmbp->pmhd->b0;
    par_for("pgen_b0", DevExeSpace(), 0,nmb-1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      // Compute face-centered fields from curl(A).
      Real dx1 = size.d_view(m).dx1;
      Real dx2 = size.d_view(m).dx2;
      Real dx3 = size.d_view(m).dx3;

      b0.x1f(m,k,j,i) = ((a3(m,k,j+1,i) - a3(m,k,j,i))/dx2 -
                         (a2(m,k+1,j,i) - a2(m,k,j,i))/dx3);
      b0.x2f(m,k,j,i) = ((a1(m,k+1,j,i) - a1(m,k,j,i))/dx3 -
                         (a3(m,k,j,i+1) - a3(m,k,j,i))/dx1);
      b0.x3f(m,k,j,i) = ((a2(m,k,j,i+1) - a2(m,k,j,i))/dx1 -
                         (a1(m,k,j+1,i) - a1(m,k,j,i))/dx2);

      // Include extra face-component at edge of block in each direction
      if (i==ie) {
        b0.x1f(m,k,j,i+1) = ((a3(m,k,j+1,i+1) - a3(m,k,j,i+1))/dx2 -
                             (a2(m,k+1,j,i+1) - a2(m,k,j,i+1))/dx3);
      }
      if (j==je) {
        b0.x2f(m,k,j+1,i) = ((a1(m,k+1,j+1,i) - a1(m,k,j+1,i))/dx3 -
                             (a3(m,k,j+1,i+1) - a3(m,k,j+1,i))/dx1);
      }
      if (k==ke) {
        b0.x3f(m,k+1,j,i) = ((a2(m,k+1,j,i+1) - a2(m,k+1,j,i))/dx1 -
                             (a1(m,k+1,j+1,i) - a1(m,k+1,j,i))/dx2);
      }
    });

    // Compute cell-centered fields
    auto &bcc_ = pmbp->pmhd->bcc0;
    par_for("pgen_bcc", DevExeSpace(), 0,nmb-1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real& w_bx = bcc_(m,IBX,k,j,i);
      Real& w_by = bcc_(m,IBY,k,j,i);
      Real& w_bz = bcc_(m,IBZ,k,j,i);
      w_bx = 0.5*(b0.x1f(m,k,j,i) + b0.x1f(m,k,j,i+1));
      w_by = 0.5*(b0.x2f(m,k,j,i) + b0.x2f(m,k,j+1,i));
      w_bz = 0.5*(b0.x3f(m,k,j,i) + b0.x3f(m,k+1,j,i));
    });
  }

  // Convert primitives to conserved
  if (pmbp->padm == nullptr) {
    if (pmbp->phydro != nullptr) {
      pmbp->phydro->peos->PrimToCons(w0_, u0_, is, ie, js, je, ks, ke);
    } else if (pmbp->pmhd != nullptr) {
      auto &bcc0_ = pmbp->pmhd->bcc0;
      pmbp->pmhd->peos->PrimToCons(w0_, bcc0_, u0_, is, ie, js, je, ks, ke);
    }
  } else {
    pmbp->pdyngr->PrimToConInit(is, ie, js, je, ks, ke);
  }

  return;
}

namespace {

//----------------------------------------------------------------------------------------
KOKKOS_INLINE_FUNCTION
static void GetBoyerLindquistCoordinates(struct bhl_pgen pgen,
                                         Real x1, Real x2, Real x3,
                                         Real *pr, Real *ptheta, Real *pphi) {
  Real rad = sqrt(SQR(x1) + SQR(x2) + SQR(x3));
  Real r = fmax((sqrt( SQR(rad) - SQR(pgen.spin) + sqrt(SQR(SQR(rad)-SQR(pgen.spin))
                      + 4.0*SQR(pgen.spin)*SQR(x3)) ) / sqrt(2.0)), 1.0);
  *pr = r;
  *ptheta = (fabs(x3/r) < 1.0) ? acos(x3/r) : acos(copysign(1.0, x3));
  *pphi = atan2(r*x2-pgen.spin*x1, pgen.spin*x2+r*x1) -
          pgen.spin*r/(SQR(r)-2.0*r+SQR(pgen.spin));
  return;
}

//----------------------------------------------------------------------------------------
// Vector potential for a uniform B-field along +y in Cartesian Kerr-Schild:
//   A_x = b0 * x3,  A_y = A_z = 0  =>  B = curl A = (0, b0, 0) untill smooth curve to zero.
// Same prescription as Kim & Most 2025 (their Eq. 21 with theta_B = 90 deg):
// asymptotically uniform B, no Wald-style spin correction.

KOKKOS_INLINE_FUNCTION
Real A1(struct bhl_pgen pgen, Real x1, Real x2, Real x3) {
  // A_x = b0 * f(x) * x3  ->  B = b0 * f(x) * y_hat, with
  //   f = 1                                           for x <= x_wall - dx_ramp
  //   f = 0.5*(1 - cos(pi*(x - x_wall)/dx_ramp))      for x_wall - dx_ramp < x < x_wall
  //   f = 0                                           for x >= x_wall
  if (x1 <= pgen.x_wall - pgen.dx_ramp) {              // modified to have a B-field only from x-min to x <= x_wall to prevent
    return pgen.b0 * x3;                               // magnetic fields initialized within the BH but excised by the event horizon,
  } else if (x1 < pgen.x_wall) {                       // uncertain if these field lines would be stuck
    Real f = 0.5*(1.0 - cos(M_PI*(x1 - pgen.x_wall)/pgen.dx_ramp));
    return pgen.b0 * f * x3;
  } else {
    return 0.0;
  }
}

KOKKOS_INLINE_FUNCTION
Real A2(struct bhl_pgen pgen, Real x1, Real x2, Real x3) {
  return 0.0;
}

KOKKOS_INLINE_FUNCTION
Real A3(struct bhl_pgen pgen, Real x1, Real x2, Real x3) {
  return 0.0;
}

} // namespace

//----------------------------------------------------------------------------------------
//----------------------------------------------------------------------------------------
//! \fn WindEquilibIntensity
//  \brief Coordinate-frame specific intensity (AthenaK i0 convention) of an
//  isotropic blackbody of energy density urad in the comoving frame of gas
//  moving with normal-frame velocity (uu_wind, 0, 0), evaluated for angle n at
//  the active boundary cell (m, ka, ja, ia).  This is the SAME analytic formula
//  used by the IC and the inner_x1 injection -- factored out so the 5 outflow
//  faces can inject the ambient wind-boosted equilibrium for their incoming
//  directions.  nh{0..3} are the components of discrete direction n (nh_c).
KOKKOS_INLINE_FUNCTION
Real WindEquilibIntensity(int m, int ka, int ja, int ia,
                          Real nh0, Real nh1, Real nh2, Real nh3,
                          Real x1v, Real x2v, Real x3v,
                          Real uu_wind, Real urad_inj,
                          bool is_minkowski, Real bh_spin,
                          const DvceArray6D<Real> &ntt,
                          const DvceArray6D<Real> &tetc,
                          const DvceArray6D<Real> &tcov) {
  Real glower[4][4], gupper[4][4];
  ComputeMetricAndInverse(x1v, x2v, x3v, is_minkowski, bh_spin, glower, gupper);
  // wind 4-velocity (normal frame), purely along x1
  Real uu1 = uu_wind;
  Real q   = glower[1][1]*uu1*uu1;
  Real uu0 = sqrt(1.0 + q);
  // boost into the local tetrad (only columns 0,1 contribute since uu2=uu3=0)
  Real ut0 = ntt(m,0,0,ka,ja,ia)*uu0 + ntt(m,0,1,ka,ja,ia)*uu1;
  Real ut1 = ntt(m,1,0,ka,ja,ia)*uu0 + ntt(m,1,1,ka,ja,ia)*uu1;
  Real ut2 = ntt(m,2,0,ka,ja,ia)*uu0 + ntt(m,2,1,ka,ja,ia)*uu1;
  Real ut3 = ntt(m,3,0,ka,ja,ia)*uu0 + ntt(m,3,1,ka,ja,ia)*uu1;
  Real un_t = ut1*nh1 + ut2*nh2 + ut3*nh3;
  Real n0_f = ut0*nh0 - un_t;                 // photon frequency in the wind frame
  Real n0  = tetc(m,0,0,ka,ja,ia);
  Real n_0 = tcov(m,0,0,ka,ja,ia)*nh0 + tcov(m,1,0,ka,ja,ia)*nh1 +
             tcov(m,2,0,ka,ja,ia)*nh2 + tcov(m,3,0,ka,ja,ia)*nh3;
  return n0*n_0*(urad_inj/(4.0*M_PI))/SQR(SQR(n0_f));
}

//! \fn WindBCs
//  \brief BHL-wind boundary conditions (wind along +x).
//         inner_x1 (-x face): INJECTION.  Dirichlet on hydro (rho0, p0,
//             uu^x=gamma_inf*v_inf), pinned face B = (0, b0, 0), thermal radiation at t0
//             boosted with the wind (same tetrad formula as IC).
//         Other 5 faces: zero-gradient outflow for hydro and face B (copy from
//             the innermost active cell).  Radiation: OUTGOING directions copy
//             (escape); INCOMING directions are set to the ambient wind-boosted
//             equilibrium at t0 via WindEquilibIntensity() (no longer zeroed).
// FIXME: Boundaries need to be adjusted for DynGRMHD

void WindBCs(Mesh *pm) {
  auto &indcs = pm->mb_indcs;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng) : 1;
  int &is = indcs.is;  int &ie  = indcs.ie;
  int &js = indcs.js;  int &je  = indcs.je;
  int &ks = indcs.ks;  int &ke  = indcs.ke;
  auto &mb_bcs = pm->pmb_pack->pmb->mb_bcs;

  // Select either Hydro or MHD
  DvceArray5D<Real> u0_, w0_;
  if (pm->pmb_pack->phydro != nullptr) {
    u0_ = pm->pmb_pack->phydro->u0;
    w0_ = pm->pmb_pack->phydro->w0;
  } else if (pm->pmb_pack->pmhd != nullptr) {
    u0_ = pm->pmb_pack->pmhd->u0;
    w0_ = pm->pmb_pack->pmhd->w0;
  }
  int nmb = pm->pmb_pack->nmb_thispack;

  // Determine if radiation is enabled
  const bool is_radiation_enabled = (pm->pmb_pack->prad != nullptr);
  DvceArray5D<Real> i0_; int nang1;
  DvceArray6D<Real> tc, norm_to_tet_, tetcov_c_;
  DualArray2D<Real> nh_c_;
  if (is_radiation_enabled) {
    i0_ = pm->pmb_pack->prad->i0;
    nang1 = pm->pmb_pack->prad->prgeo->nangles - 1;
    nh_c_ = pm->pmb_pack->prad->nh_c;
    tc    = pm->pmb_pack->prad->tet_c;
    norm_to_tet_ = pm->pmb_pack->prad->norm_to_tet;
    tetcov_c_    = pm->pmb_pack->prad->tetcov_c;
  }

  // Geometry / coord data needed for injection face metric
  auto &size = pm->pmb_pack->pmb->mb_size;
  auto &coord = pm->pmb_pack->pcoord->coord_data;

  // State captured by value into device lambdas
  const Real gm1     = bhl.gamma_adi - 1.0;
  const Real rho_inj  = bhl.rho0;
  const Real pgas_inj = bhl.rho0 * bhl.t0;
  const Real uu_wind  = bhl.uu_wind;  // gamma_inf * v_inf (normal-frame velocity)
  const Real by_inj   = bhl.b0;
  const Real urad_inj = (is_radiation_enabled) ? bhl.arad * SQR(SQR(bhl.t0)) : 0.0;

  // X1-Boundary fields:
  //   inner_x1 = injection: pin uniform horizontal B (x1f=0, x2f=by_inj, x3f=0)
  //   outer_x1 = outflow:   copy interior face values
  if (pm->pmb_pack->pmhd != nullptr) {
    auto &b0 = pm->pmb_pack->pmhd->b0;
    par_for("bfield_x1_bc", DevExeSpace(),0,(nmb-1),0,(n3-1),0,(n2-1),
    KOKKOS_LAMBDA(int m, int k, int j) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x1) == BoundaryFlag::user) {
        for (int i=0; i<ng; ++i) {
          b0.x1f(m,k,j,is-i-1) = 0.0;
          b0.x2f(m,k,j,is-i-1) = by_inj;
          if (j == n2-1) {b0.x2f(m,k,j+1,is-i-1) = by_inj;}
          b0.x3f(m,k,j,is-i-1) = 0.0;
          if (k == n3-1) {b0.x3f(m,k+1,j,is-i-1) = 0.0;}
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x1) == BoundaryFlag::user) {
        for (int i=0; i<ng; ++i) {
          b0.x1f(m,k,j,ie+i+2) = b0.x1f(m,k,j,ie+1);
          b0.x2f(m,k,j,ie+i+1) = b0.x2f(m,k,j,ie);
          if (j == n2-1) {b0.x2f(m,k,j+1,ie+i+1) = b0.x2f(m,k,j+1,ie);}
          b0.x3f(m,k,j,ie+i+1) = b0.x3f(m,k,j,ie);
          if (k == n3-1) {b0.x3f(m,k+1,j,ie+i+1) = b0.x3f(m,k+1,j,ie);}
        }
      }
    });
  }
  // ConsToPrim over X1 ghost zones + innermost/outermost X1-active zones
  if (pm->pmb_pack->phydro != nullptr) {
    pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,is-ng,is,0,(n2-1),0,(n3-1));
    pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,ie,ie+ng,0,(n2-1),0,(n3-1));
  } else if (pm->pmb_pack->pmhd != nullptr) {
    auto &b0 = pm->pmb_pack->pmhd->b0;
    auto &bcc = pm->pmb_pack->pmhd->bcc0;
    pm->pmb_pack->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,is-ng,is,0,(n2-1),0,(n3-1));
    pm->pmb_pack->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,ie,ie+ng,0,(n2-1),0,(n3-1));
  }
  // X1 hydro BC:
  //   inner_x1 = injection: Dirichlet on (rho0, p0, uu^x=gamma_inf*v_inf, uu^y=uu^z=0)
  //   outer_x1 = outflow:   pure copy from innermost active cell
  par_for("hydro_x1_bc", DevExeSpace(),0,(nmb-1),0,(n3-1),0,(n2-1),
  KOKKOS_LAMBDA(int m, int k, int j) {
    if (mb_bcs.d_view(m,BoundaryFace::inner_x1) == BoundaryFlag::user) {
      for (int i=0; i<ng; ++i) {
        int ig = is - i - 1;
        w0_(m,IDN,k,j,ig) = rho_inj;
        w0_(m,IEN,k,j,ig) = pgas_inj / gm1;
        w0_(m,IVX,k,j,ig) = uu_wind;
        w0_(m,IVY,k,j,ig) = 0.0;
        w0_(m,IVZ,k,j,ig) = 0.0;
      }
    }
    if (mb_bcs.d_view(m,BoundaryFace::outer_x1) == BoundaryFlag::user) {
      for (int i=0; i<ng; ++i) {
        int ig = ie + i + 1;
        w0_(m,IDN,k,j,ig) = w0_(m,IDN,k,j,ie);
        w0_(m,IEN,k,j,ig) = w0_(m,IEN,k,j,ie);
        w0_(m,IVX,k,j,ig) = w0_(m,IVX,k,j,ie);
        w0_(m,IVY,k,j,ig) = w0_(m,IVY,k,j,ie);
        w0_(m,IVZ,k,j,ig) = w0_(m,IVZ,k,j,ie);
      }
    }
  });
  if (is_radiation_enabled) {
    // inner_x1 = injection: thermal radiation at t0 boosted with wind (along +x)
    //                       Evaluated at active cell (k, j, is).
    // outer_x1 = outflow:   no incoming intensity, copy outgoing.
    par_for("rad_x1_bc", DevExeSpace(),0,(nmb-1),0,nang1,0,(n3-1),0,(n2-1),
    KOKKOS_LAMBDA(int m, int n, int k, int j) {
      Real nh0 = nh_c_.d_view(n,0);
      Real nh1 = nh_c_.d_view(n,1);
      Real nh2 = nh_c_.d_view(n,2);
      Real nh3 = nh_c_.d_view(n,3);
      if (mb_bcs.d_view(m,BoundaryFace::inner_x1) == BoundaryFlag::user) {
        Real &x1min = size.d_view(m).x1min;
        Real &x1max = size.d_view(m).x1max;
        Real &x2min = size.d_view(m).x2min;
        Real &x2max = size.d_view(m).x2max;
        Real &x3min = size.d_view(m).x3min;
        Real &x3max = size.d_view(m).x3max;
        Real x1v = CellCenterX(0,    indcs.nx1, x1min, x1max);  // is → local 0
        Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);
        Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);
        Real glower[4][4], gupper[4][4];
        ComputeMetricAndInverse(x1v, x2v, x3v, coord.is_minkowski, coord.bh_spin,
                                glower, gupper);
        Real uu1 = uu_wind, uu2 = 0.0, uu3 = 0.0;
        Real q   = glower[1][1]*uu1*uu1;
        Real uu0 = sqrt(1.0 + q);
        Real ut0 = (norm_to_tet_(m,0,0,k,j,is)*uu0 + norm_to_tet_(m,0,1,k,j,is)*uu1);
        Real ut1 = (norm_to_tet_(m,1,0,k,j,is)*uu0 + norm_to_tet_(m,1,1,k,j,is)*uu1);
        Real ut2 = (norm_to_tet_(m,2,0,k,j,is)*uu0 + norm_to_tet_(m,2,1,k,j,is)*uu1);
        Real ut3 = (norm_to_tet_(m,3,0,k,j,is)*uu0 + norm_to_tet_(m,3,1,k,j,is)*uu1);
        Real un_t = ut1*nh1 + ut2*nh2 + ut3*nh3;
        Real n0_f = ut0*nh0 - un_t;
        Real n0 = tc(m,0,0,k,j,is);
        Real n_0 = tetcov_c_(m,0,0,k,j,is)*nh0 + tetcov_c_(m,1,0,k,j,is)*nh1 +
                   tetcov_c_(m,2,0,k,j,is)*nh2 + tetcov_c_(m,3,0,k,j,is)*nh3;
        Real i_inj = n0*n_0*(urad_inj/(4.0*M_PI))/SQR(SQR(n0_f));
        for (int i=0; i<ng; ++i) {
          i0_(m,n,k,j,is-i-1) = i_inj;
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x1) == BoundaryFlag::user) {
        Real n1 = tc(m,0,1,k,j,ie)*nh0 + tc(m,1,1,k,j,ie)*nh1 + tc(m,2,1,k,j,ie)*nh2 + tc(m,3,1,k,j,ie)*nh3;
        // incoming (n1<0, into domain): ambient wind equilibrium; outgoing: copy (escape)
        Real x1v = CellCenterX(indcs.nx1-1, indcs.nx1, size.d_view(m).x1min, size.d_view(m).x1max);
        Real x2v = CellCenterX(j-js,        indcs.nx2, size.d_view(m).x2min, size.d_view(m).x2max);
        Real x3v = CellCenterX(k-ks,        indcs.nx3, size.d_view(m).x3min, size.d_view(m).x3max);
        Real i_amb = WindEquilibIntensity(m, k, j, ie, nh0,nh1,nh2,nh3, x1v,x2v,x3v,
                          uu_wind, urad_inj, coord.is_minkowski, coord.bh_spin,
                          norm_to_tet_, tc, tetcov_c_);
        Real val = (n1 < 0) ? i_amb : i0_(m,n,k,j,ie);
        for (int i=0; i<ng; ++i) {
          i0_(m,n,k,j,ie+i+1) = val;
        }
      }
    });
  }
  // PrimToCons on X1 ghost zones
  if (pm->pmb_pack->phydro != nullptr) {
    pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,is-ng,is-1,0,(n2-1),0,(n3-1));
    pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,ie+1,ie+ng,0,(n2-1),0,(n3-1));
  } else if (pm->pmb_pack->pmhd != nullptr) {
    auto &bcc0_ = pm->pmb_pack->pmhd->bcc0;
    pm->pmb_pack->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,is-ng,is-1,0,(n2-1),0,(n3-1));
    pm->pmb_pack->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,ie+1,ie+ng,0,(n2-1),0,(n3-1));
  }

  // X2-Boundary fields: zero-gradient outflow on both faces
  if (pm->pmb_pack->pmhd != nullptr) {
    auto &b0 = pm->pmb_pack->pmhd->b0;
    par_for("outflow_field_x2", DevExeSpace(),0,(nmb-1),0,(n3-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int k, int i) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x2) == BoundaryFlag::user) {
        for (int j=0; j<ng; ++j) {
          b0.x1f(m,k,js-j-1,i) = b0.x1f(m,k,js,i);
          if (i == n1-1) {b0.x1f(m,k,js-j-1,i+1) = b0.x1f(m,k,js,i+1);}
          b0.x2f(m,k,js-j-1,i) = b0.x2f(m,k,js,i);
          b0.x3f(m,k,js-j-1,i) = b0.x3f(m,k,js,i);
          if (k == n3-1) {b0.x3f(m,k+1,js-j-1,i) = b0.x3f(m,k+1,js,i);}
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x2) == BoundaryFlag::user) {
        for (int j=0; j<ng; ++j) {
          b0.x1f(m,k,je+j+1,i) = b0.x1f(m,k,je,i);
          if (i == n1-1) {b0.x1f(m,k,je+j+1,i+1) = b0.x1f(m,k,je,i+1);}
          b0.x2f(m,k,je+j+2,i) = b0.x2f(m,k,je+1,i);
          b0.x3f(m,k,je+j+1,i) = b0.x3f(m,k,je,i);
          if (k == n3-1) {b0.x3f(m,k+1,je+j+1,i) = b0.x3f(m,k+1,je,i);}
        }
      }
    });
  }
  // ConsToPrim over X2 ghost zones + innermost/outermost X2-active zones
  if (pm->pmb_pack->phydro != nullptr) {
    pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),js-ng,js,0,(n3-1));
    pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),je,je+ng,0,(n3-1));
  } else if (pm->pmb_pack->pmhd != nullptr) {
    auto &b0 = pm->pmb_pack->pmhd->b0;
    auto &bcc = pm->pmb_pack->pmhd->bcc0;
    pm->pmb_pack->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,0,(n1-1),js-ng,js,0,(n3-1));
    pm->pmb_pack->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,0,(n1-1),je,je+ng,0,(n3-1));
  }
  // Zero-gradient (pure copy) outflow on X2 ghost zones
  par_for("outflow_hydro_x2", DevExeSpace(),0,(nmb-1),0,(n3-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int k, int i) {
    if (mb_bcs.d_view(m,BoundaryFace::inner_x2) == BoundaryFlag::user) {
      for (int j=0; j<ng; ++j) {
        int jg = js - j - 1;
        w0_(m,IDN,k,jg,i) = w0_(m,IDN,k,js,i);
        w0_(m,IEN,k,jg,i) = w0_(m,IEN,k,js,i);
        w0_(m,IVX,k,jg,i) = w0_(m,IVX,k,js,i);
        w0_(m,IVY,k,jg,i) = w0_(m,IVY,k,js,i);
        w0_(m,IVZ,k,jg,i) = w0_(m,IVZ,k,js,i);
      }
    }
    if (mb_bcs.d_view(m,BoundaryFace::outer_x2) == BoundaryFlag::user) {
      for (int j=0; j<ng; ++j) {
        int jg = je + j + 1;
        w0_(m,IDN,k,jg,i) = w0_(m,IDN,k,je,i);
        w0_(m,IEN,k,jg,i) = w0_(m,IEN,k,je,i);
        w0_(m,IVX,k,jg,i) = w0_(m,IVX,k,je,i);
        w0_(m,IVY,k,jg,i) = w0_(m,IVY,k,je,i);
        w0_(m,IVZ,k,jg,i) = w0_(m,IVZ,k,je,i);
      }
    }
  });
  if (is_radiation_enabled) {
    par_for("outflow_rad_x2", DevExeSpace(),0,(nmb-1),0,nang1,0,(n3-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int n, int k, int i) {
      Real nh0 = nh_c_.d_view(n,0);
      Real nh1 = nh_c_.d_view(n,1);
      Real nh2 = nh_c_.d_view(n,2);
      Real nh3 = nh_c_.d_view(n,3);
      if (mb_bcs.d_view(m,BoundaryFace::inner_x2) == BoundaryFlag::user) {
        Real n2 = tc(m,0,2,k,js,i)*nh0 + tc(m,1,2,k,js,i)*nh1 + tc(m,2,2,k,js,i)*nh2 + tc(m,3,2,k,js,i)*nh3;
        // incoming (n2>0, into domain): ambient wind equilibrium; outgoing: copy (escape)
        Real x1v = CellCenterX(i-is, indcs.nx1, size.d_view(m).x1min, size.d_view(m).x1max);
        Real x2v = CellCenterX(0,    indcs.nx2, size.d_view(m).x2min, size.d_view(m).x2max);
        Real x3v = CellCenterX(k-ks, indcs.nx3, size.d_view(m).x3min, size.d_view(m).x3max);
        Real i_amb = WindEquilibIntensity(m, k, js, i, nh0,nh1,nh2,nh3, x1v,x2v,x3v,
                          uu_wind, urad_inj, coord.is_minkowski, coord.bh_spin,
                          norm_to_tet_, tc, tetcov_c_);
        Real val = (n2 > 0) ? i_amb : i0_(m,n,k,js,i);
        for (int j=0; j<ng; ++j) {
          i0_(m,n,k,js-j-1,i) = val;
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x2) == BoundaryFlag::user) {
        Real n2 = tc(m,0,2,k,je,i)*nh0 + tc(m,1,2,k,je,i)*nh1 + tc(m,2,2,k,je,i)*nh2 + tc(m,3,2,k,je,i)*nh3;
        // incoming (n2<0, into domain): ambient wind equilibrium; outgoing: copy (escape)
        Real x1v = CellCenterX(i-is,         indcs.nx1, size.d_view(m).x1min, size.d_view(m).x1max);
        Real x2v = CellCenterX(indcs.nx2-1,  indcs.nx2, size.d_view(m).x2min, size.d_view(m).x2max);
        Real x3v = CellCenterX(k-ks,         indcs.nx3, size.d_view(m).x3min, size.d_view(m).x3max);
        Real i_amb = WindEquilibIntensity(m, k, je, i, nh0,nh1,nh2,nh3, x1v,x2v,x3v,
                          uu_wind, urad_inj, coord.is_minkowski, coord.bh_spin,
                          norm_to_tet_, tc, tetcov_c_);
        Real val = (n2 < 0) ? i_amb : i0_(m,n,k,je,i);
        for (int j=0; j<ng; ++j) {
          i0_(m,n,k,je+j+1,i) = val;
        }
      }
    });
  }
  // PrimToCons on X2 ghost zones
  if (pm->pmb_pack->phydro != nullptr) {
    pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),js-ng,js-1,0,(n3-1));
    pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),je+1,je+ng,0,(n3-1));
  } else if (pm->pmb_pack->pmhd != nullptr) {
    auto &bcc0_ = pm->pmb_pack->pmhd->bcc0;
    pm->pmb_pack->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,0,(n1-1),js-ng,js-1,0,(n3-1));
    pm->pmb_pack->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,0,(n1-1),je+1,je+ng,0,(n3-1));
  }

  // X3-Boundary fields: zero-gradient outflow on both faces
  if (pm->pmb_pack->pmhd != nullptr) {
    auto &b0 = pm->pmb_pack->pmhd->b0;
    par_for("outflow_field_x3", DevExeSpace(),0,(nmb-1),0,(n2-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int j, int i) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x3) == BoundaryFlag::user) {
        for (int k=0; k<ng; ++k) {
          b0.x1f(m,ks-k-1,j,i) = b0.x1f(m,ks,j,i);
          if (i == n1-1) {b0.x1f(m,ks-k-1,j,i+1) = b0.x1f(m,ks,j,i+1);}
          b0.x2f(m,ks-k-1,j,i) = b0.x2f(m,ks,j,i);
          if (j == n2-1) {b0.x2f(m,ks-k-1,j+1,i) = b0.x2f(m,ks,j+1,i);}
          b0.x3f(m,ks-k-1,j,i) = b0.x3f(m,ks,j,i);
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x3) == BoundaryFlag::user) {
        for (int k=0; k<ng; ++k) {
          b0.x1f(m,ke+k+1,j,i) = b0.x1f(m,ke,j,i);
          if (i == n1-1) {b0.x1f(m,ke+k+1,j,i+1) = b0.x1f(m,ke,j,i+1);}
          b0.x2f(m,ke+k+1,j,i) = b0.x2f(m,ke,j,i);
          if (j == n2-1) {b0.x2f(m,ke+k+1,j+1,i) = b0.x2f(m,ke,j+1,i);}
          b0.x3f(m,ke+k+2,j,i) = b0.x3f(m,ke+1,j,i);
        }
      }
    });
  }
  // ConsToPrim over X3 ghost zones + innermost/outermost X3-active zones
  if (pm->pmb_pack->phydro != nullptr) {
    pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),0,(n2-1),ks-ng,ks);
    pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),0,(n2-1),ke,ke+ng);
  } else if (pm->pmb_pack->pmhd != nullptr) {
    auto &b0 = pm->pmb_pack->pmhd->b0;
    auto &bcc = pm->pmb_pack->pmhd->bcc0;
    pm->pmb_pack->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,0,(n1-1),0,(n2-1),ks-ng,ks);
    pm->pmb_pack->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,0,(n1-1),0,(n2-1),ke,ke+ng);
  }
  // Zero-gradient (pure copy) outflow on X3 ghost zones
  par_for("outflow_hydro_x3", DevExeSpace(),0,(nmb-1),0,(n2-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int j, int i) {
    if (mb_bcs.d_view(m,BoundaryFace::inner_x3) == BoundaryFlag::user) {
      for (int k=0; k<ng; ++k) {
        int kg = ks - k - 1;
        w0_(m,IDN,kg,j,i) = w0_(m,IDN,ks,j,i);
        w0_(m,IEN,kg,j,i) = w0_(m,IEN,ks,j,i);
        w0_(m,IVX,kg,j,i) = w0_(m,IVX,ks,j,i);
        w0_(m,IVY,kg,j,i) = w0_(m,IVY,ks,j,i);
        w0_(m,IVZ,kg,j,i) = w0_(m,IVZ,ks,j,i);
      }
    }
    if (mb_bcs.d_view(m,BoundaryFace::outer_x3) == BoundaryFlag::user) {
      for (int k=0; k<ng; ++k) {
        int kg = ke + k + 1;
        w0_(m,IDN,kg,j,i) = w0_(m,IDN,ke,j,i);
        w0_(m,IEN,kg,j,i) = w0_(m,IEN,ke,j,i);
        w0_(m,IVX,kg,j,i) = w0_(m,IVX,ke,j,i);
        w0_(m,IVY,kg,j,i) = w0_(m,IVY,ke,j,i);
        w0_(m,IVZ,kg,j,i) = w0_(m,IVZ,ke,j,i);
      }
    }
  });
  if (is_radiation_enabled) {
    par_for("outflow_rad_x3", DevExeSpace(),0,(nmb-1),0,nang1,0,(n2-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int n, int j, int i) {
      Real nh0 = nh_c_.d_view(n,0);
      Real nh1 = nh_c_.d_view(n,1);
      Real nh2 = nh_c_.d_view(n,2);
      Real nh3 = nh_c_.d_view(n,3);
      if (mb_bcs.d_view(m,BoundaryFace::inner_x3) == BoundaryFlag::user) {
        Real n3 = tc(m,0,3,ks,j,i)*nh0 + tc(m,1,3,ks,j,i)*nh1 + tc(m,2,3,ks,j,i)*nh2 + tc(m,3,3,ks,j,i)*nh3;
        // incoming (n3>0, into domain): ambient wind equilibrium; outgoing: copy (escape)
        Real x1v = CellCenterX(i-is, indcs.nx1, size.d_view(m).x1min, size.d_view(m).x1max);
        Real x2v = CellCenterX(j-js, indcs.nx2, size.d_view(m).x2min, size.d_view(m).x2max);
        Real x3v = CellCenterX(0,    indcs.nx3, size.d_view(m).x3min, size.d_view(m).x3max);
        Real i_amb = WindEquilibIntensity(m, ks, j, i, nh0,nh1,nh2,nh3, x1v,x2v,x3v,
                          uu_wind, urad_inj, coord.is_minkowski, coord.bh_spin,
                          norm_to_tet_, tc, tetcov_c_);
        Real val = (n3 > 0) ? i_amb : i0_(m,n,ks,j,i);
        for (int k=0; k<ng; ++k) {
          i0_(m,n,ks-k-1,j,i) = val;
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x3) == BoundaryFlag::user) {
        Real n3 = tc(m,0,3,ke,j,i)*nh0 + tc(m,1,3,ke,j,i)*nh1 + tc(m,2,3,ke,j,i)*nh2 + tc(m,3,3,ke,j,i)*nh3;
        // incoming (n3<0, into domain): ambient wind equilibrium; outgoing: copy (escape)
        Real x1v = CellCenterX(i-is,        indcs.nx1, size.d_view(m).x1min, size.d_view(m).x1max);
        Real x2v = CellCenterX(j-js,        indcs.nx2, size.d_view(m).x2min, size.d_view(m).x2max);
        Real x3v = CellCenterX(indcs.nx3-1, indcs.nx3, size.d_view(m).x3min, size.d_view(m).x3max);
        Real i_amb = WindEquilibIntensity(m, ke, j, i, nh0,nh1,nh2,nh3, x1v,x2v,x3v,
                          uu_wind, urad_inj, coord.is_minkowski, coord.bh_spin,
                          norm_to_tet_, tc, tetcov_c_);
        Real val = (n3 < 0) ? i_amb : i0_(m,n,ke,j,i);
        for (int k=0; k<ng; ++k) {
          i0_(m,n,ke+k+1,j,i) = val;
        }
      }
    });
  }
  // PrimToCons on X3 ghost zones
  if (pm->pmb_pack->phydro != nullptr) {
    pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),0,(n2-1),ks-ng,ks-1);
    pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),0,(n2-1),ke+1,ke+ng);
  } else if (pm->pmb_pack->pmhd != nullptr) {
    auto &bcc0_ = pm->pmb_pack->pmhd->bcc0;
    pm->pmb_pack->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,0,(n1-1),0,(n2-1),ks-ng,ks-1);
    pm->pmb_pack->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,0,(n1-1),0,(n2-1),ke+1,ke+ng);
  }

  return;
}

//----------------------------------------------------------------------------------------
// Function for computing accretion fluxes through constant spherical KS radius surfaces

void WindFluxes(HistoryData *pdata, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;

  bool &flat = pmbp->pcoord->coord_data.is_minkowski;
  Real &spin = pmbp->pcoord->coord_data.bh_spin;

  int nvars; Real gamma; bool is_mhd = false;
  DvceArray5D<Real> w0_, bcc0_;
  if (pmbp->phydro != nullptr) {
    nvars = pmbp->phydro->nhydro + pmbp->phydro->nscalars;
    gamma = pmbp->phydro->peos->eos_data.gamma;
    w0_ = pmbp->phydro->w0;
  } else if (pmbp->pmhd != nullptr) {
    is_mhd = true;
    nvars = pmbp->pmhd->nmhd + pmbp->pmhd->nscalars;
    gamma = pmbp->pmhd->peos->eos_data.gamma;
    w0_ = pmbp->pmhd->w0;
    bcc0_ = pmbp->pmhd->bcc0;
  }

  Real to_ien = 1.;
  if (pmbp->pdyngr != nullptr) {
    to_ien = 1.0 / (gamma - 1.);
  }

  auto &grids = pm->pgen->spherical_grids;
  int nradii = grids.size();
  // per radius: mdot, edot, ldot, [phi], pdot_x, pdot_y, pdot_z
  int nflux = (is_mhd) ? 7 : 6;
  int ip = (is_mhd) ? 4 : 3;   // index of first momentum-flux slot

  // Volume integrals over two shells, r_in < r < r_out, with
  //   r_in = grids[1] (r=3), r_out = grids[2] (r=12) and grids[3] (r=48).
  // Per shell: Sx,Sy,Sz (gravitational source on gas) and Px,Py,Pz (gas momentum).
  const int nshell = 2;
  const int nvol = 6;
  const int ivol = nradii*nflux;   // first volume-integral slot

  pdata->nhist = nradii*nflux + nshell*nvol;  
  if (pdata->nhist > NHISTORY_VARIABLES) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "User history function specified pdata->nhist larger than"
              << " NHISTORY_VARIABLES" << std::endl;
    exit(EXIT_FAILURE);
  }
  for (int g=0; g<nradii; ++g) {
    std::stringstream stream;
    stream << std::fixed << std::setprecision(1) << grids[g]->radius;
    std::string rad_str = stream.str();
    pdata->label[nflux*g+0] = "mdot_" + rad_str;
    pdata->label[nflux*g+1] = "edot_" + rad_str;
    pdata->label[nflux*g+2] = "ldot_" + rad_str;
    if (is_mhd) {
      pdata->label[nflux*g+3] = "phi_" + rad_str;
    }
    pdata->label[nflux*g+ip+0] = "pxdot_" + rad_str;
    pdata->label[nflux*g+ip+1] = "pydot_" + rad_str;
    pdata->label[nflux*g+ip+2] = "pzdot_" + rad_str;
  }

  for (int s=0; s<nshell; ++s) {
    std::stringstream stream;
    stream << std::fixed << std::setprecision(1) << grids[2+s]->radius;
    std::string rad_str = stream.str();
    pdata->label[ivol+nvol*s+0] = "Sx_" + rad_str;
    pdata->label[ivol+nvol*s+1] = "Sy_" + rad_str;
    pdata->label[ivol+nvol*s+2] = "Sz_" + rad_str;
    pdata->label[ivol+nvol*s+3] = "Px_" + rad_str;
    pdata->label[ivol+nvol*s+4] = "Py_" + rad_str;
    pdata->label[ivol+nvol*s+5] = "Pz_" + rad_str;
  }

  DualArray2D<Real> interpolated_bcc;
  for (int g=0; g<nradii; ++g) {
    pdata->hdata[nflux*g+0] = 0.0;
    pdata->hdata[nflux*g+1] = 0.0;
    pdata->hdata[nflux*g+2] = 0.0;
    if (is_mhd) pdata->hdata[nflux*g+3] = 0.0;
    pdata->hdata[nflux*g+ip+0] = 0.0;
    pdata->hdata[nflux*g+ip+1] = 0.0;
    pdata->hdata[nflux*g+ip+2] = 0.0;

    if (is_mhd) {
      grids[g]->InterpolateToSphere(3, bcc0_);
      Kokkos::realloc(interpolated_bcc, grids[g]->nangles, 3);
      Kokkos::deep_copy(interpolated_bcc, grids[g]->interp_vals);
      interpolated_bcc.template modify<DevExeSpace>();
      interpolated_bcc.template sync<HostMemSpace>();
    }
    grids[g]->InterpolateToSphere(nvars, w0_);

    for (int n=0; n<grids[g]->nangles; ++n) {
      Real r = grids[g]->radius;
      Real theta = grids[g]->polar_pos.h_view(n,0);
      Real phi = grids[g]->polar_pos.h_view(n,1);
      Real x1 = grids[g]->interp_coord.h_view(n,0);
      Real x2 = grids[g]->interp_coord.h_view(n,1);
      Real x3 = grids[g]->interp_coord.h_view(n,2);
      Real glower[4][4], gupper[4][4];
      ComputeMetricAndInverse(x1,x2,x3,flat,spin,glower,gupper);

      Real &int_dn = grids[g]->interp_vals.h_view(n,IDN);
      Real &int_vx = grids[g]->interp_vals.h_view(n,IVX);
      Real &int_vy = grids[g]->interp_vals.h_view(n,IVY);
      Real &int_vz = grids[g]->interp_vals.h_view(n,IVZ);
      Real int_ie = grids[g]->interp_vals.h_view(n,IEN)*to_ien;

      Real int_bx = 0.0, int_by = 0.0, int_bz = 0.0;
      if (is_mhd) {
        int_bx = interpolated_bcc.h_view(n,IBX);
        int_by = interpolated_bcc.h_view(n,IBY);
        int_bz = interpolated_bcc.h_view(n,IBZ);
      }

      Real q = glower[1][1]*int_vx*int_vx + 2.0*glower[1][2]*int_vx*int_vy +
               2.0*glower[1][3]*int_vx*int_vz + glower[2][2]*int_vy*int_vy +
               2.0*glower[2][3]*int_vy*int_vz + glower[3][3]*int_vz*int_vz;
      Real alpha = sqrt(-1.0/gupper[0][0]);
      Real lor = sqrt(1.0 + q);
      Real u0 = lor/alpha;
      Real u1 = int_vx - alpha * lor * gupper[0][1];
      Real u2 = int_vy - alpha * lor * gupper[0][2];
      Real u3 = int_vz - alpha * lor * gupper[0][3];

      Real u_0 = glower[0][0]*u0 + glower[0][1]*u1 + glower[0][2]*u2 + glower[0][3]*u3;
      Real u_1 = glower[1][0]*u0 + glower[1][1]*u1 + glower[1][2]*u2 + glower[1][3]*u3;
      Real u_2 = glower[2][0]*u0 + glower[2][1]*u1 + glower[2][2]*u2 + glower[2][3]*u3;
      Real u_3 = glower[3][0]*u0 + glower[3][1]*u1 + glower[3][2]*u2 + glower[3][3]*u3;

      Real b0 = u_1*int_bx + u_2*int_by + u_3*int_bz;
      Real b1 = (int_bx + b0 * u1) / u0;
      Real b2 = (int_by + b0 * u2) / u0;
      Real b3 = (int_bz + b0 * u3) / u0;

      Real b_0 = glower[0][0]*b0 + glower[0][1]*b1 + glower[0][2]*b2 + glower[0][3]*b3;
      Real b_1 = glower[1][0]*b0 + glower[1][1]*b1 + glower[1][2]*b2 + glower[1][3]*b3;
      Real b_2 = glower[2][0]*b0 + glower[2][1]*b1 + glower[2][2]*b2 + glower[2][3]*b3;
      Real b_3 = glower[3][0]*b0 + glower[3][1]*b1 + glower[3][2]*b2 + glower[3][3]*b3;
      Real b_sq = b0*b_0 + b1*b_1 + b2*b_2 + b3*b_3;

      Real a2 = SQR(spin);
      Real rad2 = SQR(x1)+SQR(x2)+SQR(x3);
      Real r2 = SQR(r);
      Real sth = sin(theta);
      Real sph = sin(phi);
      Real cph = cos(phi);
      Real drdx = r*x1/(2.0*r2 - rad2 + a2);
      Real drdy = r*x2/(2.0*r2 - rad2 + a2);
      Real drdz = (r*x3 + a2*x3/r)/(2.0*r2-rad2+a2);
      Real ur  = drdx *u1 + drdy *u2 + drdz *u3;
      Real br  = drdx *b1 + drdy *b2 + drdz *b3;
      Real u_ph = (-r*sph-spin*cph)*sth*u_1 + (r*cph-spin*sph)*sth*u_2;
      Real b_ph = (-r*sph-spin*cph)*sth*b_1 + (r*cph-spin*sph)*sth*b_2;

      Real &domega = grids[g]->solid_angles.h_view(n);
      Real sqrtmdet = (r2+SQR(spin*cos(theta)));

      pdata->hdata[nflux*g+0] += -1.0*int_dn*ur*sqrtmdet*domega;

      Real t1_0 = (int_dn + gamma*int_ie + b_sq)*ur*u_0 - br*b_0;
      pdata->hdata[nflux*g+1] += -1.0*t1_0*sqrtmdet*domega;

      Real t1_3 = (int_dn + gamma*int_ie + b_sq)*ur*u_ph - br*b_ph;
      pdata->hdata[nflux*g+2] += t1_3*sqrtmdet*domega;

      if (is_mhd) {
        pdata->hdata[nflux*g+3] += 0.5*fabs(br*u0 - b0*ur)*sqrtmdet*domega;
      }

      Real wtot = int_dn + gamma*int_ie + b_sq;
      Real ptot = (gamma - 1.0)*int_ie + 0.5*b_sq;
      Real t1_x = wtot*ur*u_1 - br*b_1 + ptot*drdx;
      Real t1_y = wtot*ur*u_2 - br*b_2 + ptot*drdy;
      Real t1_z = wtot*ur*u_3 - br*b_3 + ptot*drdz;
      pdata->hdata[nflux*g+ip+0] += -1.0*t1_x*sqrtmdet*domega;
      pdata->hdata[nflux*g+ip+1] += -1.0*t1_y*sqrtmdet*domega;
      pdata->hdata[nflux*g+ip+2] += -1.0*t1_z*sqrtmdet*domega;
    }
  }

  // ---- Volume integrals over shells r_in < r_KS < r_out -----------------------------
  // S_i = (1/2) T^{mu nu} d_i g_{mu nu}: gravitational force density on the gas
  //       (the same geometric source term AthenaK adds to the momentum equation).
  // P_i = T^t_i = u0(IM1..IM3): gas momentum density.
  // sqrt(-g) = 1 in Cartesian Kerr-Schild, so dV = dx dy dz.
  const Real r_in = grids[1]->radius;
  const Real r_o1 = grids[2]->radius;
  const Real r_o2 = grids[3]->radius;

  auto &indcs = pm->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  DvceArray5D<Real> u0_ = (is_mhd) ? pmbp->pmhd->u0 : pmbp->phydro->u0;
  const Real gam = gamma;
  const bool mhd = is_mhd;
  const bool flat_ = flat;
  const Real spin_ = spin;

  array_sum::GlobalSum vol_sum;
  Kokkos::parallel_reduce("bhl_vol_hist", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, array_sum::GlobalSum &mb_sum) {
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

    Real x1v = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    Real x2v = CellCenterX(j-js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    Real x3v = CellCenterX(k-ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);

    // Kerr-Schild radius of the cell center; skip cells outside both shells
    Real a2 = SQR(spin_);
    Real rr2 = SQR(x1v) + SQR(x2v) + SQR(x3v);
    Real r = sqrt(0.5*(rr2 - a2 + sqrt(SQR(rr2 - a2) + 4.0*a2*SQR(x3v))));
    if (r <= r_in || r >= r_o2) return;

    Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

    Real glower[4][4], gupper[4][4];
    ComputeMetricAndInverse(x1v, x2v, x3v, flat_, spin_, glower, gupper);

    // Contravariant 4-velocity from normal-frame primitive velocity
    Real rho = w0_(m,IDN,k,j,i);
    Real ie  = w0_(m,IEN,k,j,i);
    Real uu1 = w0_(m,IVX,k,j,i);
    Real uu2 = w0_(m,IVY,k,j,i);
    Real uu3 = w0_(m,IVZ,k,j,i);
    Real q = glower[1][1]*uu1*uu1 + 2.0*glower[1][2]*uu1*uu2 + 2.0*glower[1][3]*uu1*uu3
           + glower[2][2]*uu2*uu2 + 2.0*glower[2][3]*uu2*uu3 + glower[3][3]*uu3*uu3;
    Real alpha = sqrt(-1.0/gupper[0][0]);
    Real lor = sqrt(1.0 + q);
    Real uc[4];
    uc[0] = lor/alpha;
    uc[1] = uu1 - alpha*lor*gupper[0][1];
    uc[2] = uu2 - alpha*lor*gupper[0][2];
    uc[3] = uu3 - alpha*lor*gupper[0][3];

    // Contravariant 4-magnetic field (zero for pure hydro)
    Real bc[4] = {0.0, 0.0, 0.0, 0.0};
    Real b_sq = 0.0;
    if (mhd) {
      Real u_1 = glower[1][0]*uc[0] + glower[1][1]*uc[1] + glower[1][2]*uc[2]
               + glower[1][3]*uc[3];
      Real u_2 = glower[2][0]*uc[0] + glower[2][1]*uc[1] + glower[2][2]*uc[2]
               + glower[2][3]*uc[3];
      Real u_3 = glower[3][0]*uc[0] + glower[3][1]*uc[1] + glower[3][2]*uc[2]
               + glower[3][3]*uc[3];
      Real bb1 = bcc0_(m,IBX,k,j,i);
      Real bb2 = bcc0_(m,IBY,k,j,i);
      Real bb3 = bcc0_(m,IBZ,k,j,i);
      bc[0] = u_1*bb1 + u_2*bb2 + u_3*bb3;
      bc[1] = (bb1 + bc[0]*uc[1])/uc[0];
      bc[2] = (bb2 + bc[0]*uc[2])/uc[0];
      bc[3] = (bb3 + bc[0]*uc[3])/uc[0];
      for (int mu=0; mu<4; ++mu) {
        for (int nu=0; nu<4; ++nu) {
          b_sq += glower[mu][nu]*bc[mu]*bc[nu];
        }
      }
    }

    // T^{mu nu} = w u^mu u^nu + p_tot g^{mu nu} - b^mu b^nu, contracted with d_i g_{mu nu}
    Real wtot = rho + gam*ie + b_sq;
    Real ptot = (gam - 1.0)*ie + 0.5*b_sq;
    Real dg_dx1[4][4], dg_dx2[4][4], dg_dx3[4][4];
    ComputeMetricDerivatives(x1v, x2v, x3v, flat_, spin_, dg_dx1, dg_dx2, dg_dx3);
    Real s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (int mu=0; mu<4; ++mu) {
      for (int nu=0; nu<4; ++nu) {
        Real tt = wtot*uc[mu]*uc[nu] + ptot*gupper[mu][nu] - bc[mu]*bc[nu];
        s1 += 0.5*dg_dx1[mu][nu]*tt;
        s2 += 0.5*dg_dx2[mu][nu]*tt;
        s3 += 0.5*dg_dx3[mu][nu]*tt;
      }
    }

    // Accumulate into each shell this cell lies in (shell 0: r<r_o1, shell 1: r<r_o2)
    array_sum::GlobalSum hvars;
    for (int s=0; s<2; ++s) {
      Real r_out = (s == 0) ? r_o1 : r_o2;
      if (r < r_out) {
        int n0 = ivol + 6*s;
        hvars.the_array[n0+0] = vol*s1;
        hvars.the_array[n0+1] = vol*s2;
        hvars.the_array[n0+2] = vol*s3;
        hvars.the_array[n0+3] = vol*u0_(m,IM1,k,j,i);
        hvars.the_array[n0+4] = vol*u0_(m,IM2,k,j,i);
        hvars.the_array[n0+5] = vol*u0_(m,IM3,k,j,i);
      }
    }
    mb_sum += hvars;
  }, Kokkos::Sum<array_sum::GlobalSum>(vol_sum));
  Kokkos::fence();

  for (int n=ivol; n<ivol+nshell*nvol; ++n) {
    pdata->hdata[n] = vol_sum.the_array[n];
  }

  for (int n=pdata->nhist; n<NHISTORY_VARIABLES; ++n) {
    pdata->hdata[n] = 0.0;
  }

  return;
}
