/*                    _
                     | |    Mobile Robot Programming Toolkit (MRPT)
 _ __ ___  _ __ _ __ | |_
| '_ ` _ \| '__| '_ \| __|          https://www.mrpt.org/
| | | | | | |  | |_) | |_
|_| |_| |_|_|  | .__/ \__|     https://github.com/MRPT/mrpt/
               | |
               |_|

 Copyright (c) 2005-2026, Individual contributors, see AUTHORS file
 See: https://www.mrpt.org/Authors - All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
*/

#include <mrpt/core/cpu.h>
#include <mrpt/math/TPose2D.h>
#include <mrpt/poses/CPosePDFGaussian.h>
#include <mrpt/random.h>
#include <mrpt/tfest/se2.h>

#include "se2_l2_internal.h"

using namespace mrpt;
using namespace mrpt::tfest;
using namespace mrpt::poses;
using namespace mrpt::math;
using namespace std;

// Wrapper:
bool tfest::se2_l2(
    const TMatchingPairList& in_correspondences, CPosePDFGaussian& out_transformation)
{
  mrpt::math::TPose2D p;
  const bool ret = tfest::se2_l2(in_correspondences, p, &out_transformation.cov);
  out_transformation.mean = CPose2D(p);
  return ret;
}

// Non-vectorized version
namespace
{
mrpt::tfest::internal::se2_l2_impl_return_t se2_l2_impl(const TMatchingPairList& in_correspondences)
{
  const size_t N = in_correspondences.size();
  ASSERT_(N >= 2);

  const double N_inv = 1.0 / static_cast<double>(N);

  // Both point sets are shifted by a pivot (the first pair) and accumulated
  // in double precision, to avoid cancellation errors for points far from
  // the origin. Ax and Ay are invariant to these shifts.
  const typed::Length x0a = typed::metres(in_correspondences[0].global.x);
  const typed::Length y0a = typed::metres(in_correspondences[0].global.y);
  const typed::Length x0b = typed::metres(in_correspondences[0].local.x);
  const typed::Length y0b = typed::metres(in_correspondences[0].local.y);

  typed::Length SumXa{};
  typed::Length SumXb{};
  typed::Length SumYa{};
  typed::Length SumYb{};
  typed::Area Sxx{};
  typed::Area Sxy{};
  typed::Area Syx{};
  typed::Area Syy{};

  for (const auto& p : in_correspondences)
  {
    // Get the pair of points in the correspondence:
    const typed::Length xa = typed::metres(p.global.x) - x0a;
    const typed::Length ya = typed::metres(p.global.y) - y0a;
    const typed::Length xb = typed::metres(p.local.x) - x0b;
    const typed::Length yb = typed::metres(p.local.y) - y0b;

    // Compute the terms:
    SumXa += xa;
    SumYa += ya;

    SumXb += xb;
    SumYb += yb;

    Sxx += xa * xb;
    Sxy += xa * yb;
    Syx += ya * xb;
    Syy += ya * yb;
  }  // End of "for all correspondences"...

  mrpt::tfest::internal::se2_l2_impl_return_t ret;

  ret.mean_x_a = x0a + SumXa * N_inv;
  ret.mean_y_a = y0a + SumYa * N_inv;
  ret.mean_x_b = x0b + SumXb * N_inv;
  ret.mean_y_b = y0b + SumYb * N_inv;

  // Auxiliary variables Ax,Ay:
  ret.Ax = static_cast<double>(N) * (Sxx + Syy) - SumXa * SumXb - SumYa * SumYb;
  ret.Ay = SumXa * SumYb + static_cast<double>(N) * (Syx - Sxy) - SumXb * SumYa;

  return ret;
}

}  // namespace

/*---------------------------------------------------------------
      leastSquareErrorRigidTransformation

   Compute the best transformation (x,y,phi) given a set of
  correspondences between 2D points in two different maps.
   This method is intensively used within ICP.
  ---------------------------------------------------------------*/
bool tfest::se2_l2(
    const TMatchingPairList& in_correspondences,
    TPose2D& out_transformation,
    CMatrixDouble33* out_estimateCovariance)
{
  internal::se2_pose_t pose;
  typed::NormalizedPose2Covariance covariance;
  const bool ret = internal::se2_l2_typed(
      in_correspondences, pose, out_estimateCovariance != nullptr ? &covariance : nullptr);
  if (in_correspondences.size() < 2)
  {
    return ret;
  }
  out_transformation.x = pose.x.numerical_value_in(mp_units::si::metre);
  out_transformation.y = pose.y.numerical_value_in(mp_units::si::metre);
  out_transformation.phi = pose.phi.numerical_value_in(mp_units::si::radian);
  if (ret && out_estimateCovariance != nullptr)
  {
    *out_estimateCovariance = typed::untyped(covariance);
  }
  return ret;
}

bool tfest::internal::se2_l2_typed(
    const TMatchingPairList& in_correspondences,
    se2_pose_t& out_transformation,
    typed::NormalizedPose2Covariance* out_estimateCovariance)
{
  MRPT_START

  using mp_units::one;
  using mp_units::si::radian;
  using typed::squared;

  const size_t N = in_correspondences.size();

  if (N < 2)
  {
    return false;
  }

  const double N_inv = 1.0 / static_cast<double>(N);

  // ----------------------------------------------------------------------
  // Compute the estimated pose. Notation from the paper:
  // "Mobile robot motion estimation by 2d scan matching with genetic and
  // iterative
  // closest point algorithms", J.L. Martinez, J. Gonzalez, J. Morales,
  // A. Mandow, A.J. Garcia-Cerezo, Journal of Field Robotics, 23(1):21-34,
  // 2006.
  // ----------------------------------------------------------------------

  // ----------------------------------------------------------------------
  //  For the formulas of the covariance, see:
  //   https://www.mrpt.org/paper-occupancy-grid-matching/
  //   and Jose Luis Blanco's PhD thesis.
  // ----------------------------------------------------------------------
  internal::se2_l2_impl_return_t implRet;
#if MRPT_ARCH_INTEL_COMPATIBLE
  if (mrpt::cpu::supports(mrpt::cpu::feature::SSE2))
  {
    implRet = mrpt::tfest::internal::se2_l2_impl_SSE2(in_correspondences);
  }
  else
#endif
  {
    implRet = se2_l2_impl(in_correspondences);
  }

  out_transformation.phi = (implRet.Ax != typed::Area::zero() || implRet.Ay != typed::Area::zero())
                               ? mp_units::si::atan2(implRet.Ay, implRet.Ax).in(radian)
                               : typed::Angle::zero();

  const typed::Ratio ccos = typed::cosine(out_transformation.phi);
  const typed::Ratio csin = typed::sine(out_transformation.phi);

  out_transformation.x = implRet.mean_x_a - implRet.mean_x_b * ccos + implRet.mean_y_b * csin;
  out_transformation.y = implRet.mean_y_a - implRet.mean_x_b * csin - implRet.mean_y_b * ccos;

  if (out_estimateCovariance)
  {
    // Compute the normalized covariance matrix: the covariance of the pose divided by the variance
    // of the points, σ_p² in m².
    // -------------------------------------------
    typed::Area var_x_a{};
    typed::Area var_y_a{};
    typed::Area var_x_b{};
    typed::Area var_y_b{};
    const double N_1_inv = 1.0 / static_cast<double>(N - 1);

    // 0) Precompute the unbiased variances estimations:
    // ----------------------------------------------------
    for (const auto& in_correspondence : in_correspondences)
    {
      var_x_a += squared(typed::metres(in_correspondence.global.x) - implRet.mean_x_a);
      var_y_a += squared(typed::metres(in_correspondence.global.y) - implRet.mean_y_a);
      var_x_b += squared(typed::metres(in_correspondence.local.x) - implRet.mean_x_b);
      var_y_b += squared(typed::metres(in_correspondence.local.y) - implRet.mean_y_b);
    }
    var_x_a *= N_1_inv;  //  /= (N-1)
    var_y_a *= N_1_inv;
    var_x_b *= N_1_inv;
    var_y_b *= N_1_inv;

    // 1) Compute  BETA = s_Delta^2 / s_p^2
    // --------------------------------
    const typed::Area BETA = (var_x_a + var_y_a + var_x_b + var_y_b) *
                             pow(static_cast<double>(N), 2.0) * static_cast<double>(N - 1);

    // 2) And the final covariance matrix:
    //  (remember: this matrix has yet to be
    //   multiplied by var_p to be the actual covariance!)
    // -------------------------------------------------------
    const auto D = squared(implRet.Ax) + squared(implRet.Ay);  // m⁴
    if (D == D.zero())
    {
      // Degenerate geometry (e.g. all local points coincide): the rotation
      // and its uncertainty are undefined.
      return false;
    }

    // The derivatives of the angle by the means of the local points, 1/m, are read in radians: the
    // angle of the fit is in radians.
    const auto a = implRet.mean_x_b * implRet.Ay + implRet.mean_y_b * implRet.Ax;  // m³
    const auto b = implRet.mean_x_b * implRet.Ax - implRet.mean_y_b * implRet.Ay;  // m³

    typed::NormalizedPose2Covariance& C = *out_estimateCovariance;
    const typed::Ratio C01 = -BETA * a * b / squared(D);
    const typed::AnglePerLength C02 = BETA * a / mp_units::pow<3, 2>(D) * radian;
    const typed::AnglePerLength C12 =
        BETA * (implRet.mean_y_b * implRet.Ay - implRet.mean_x_b * implRet.Ax) /
        mp_units::pow<3, 2>(D) * radian;
    C.at<0, 0>(2.0 * N_inv * one + BETA * squared(a / D));
    C.at<1, 1>(2.0 * N_inv * one + BETA * squared(b / D));
    C.at<2, 2>(BETA / D * (radian * radian));
    C.at<0, 1>(C01);
    C.at<1, 0>(C01);
    C.at<0, 2>(C02);
    C.at<2, 0>(C02);
    C.at<1, 2>(C12);
    C.at<2, 1>(C12);
  }

  return true;

  MRPT_END
}
