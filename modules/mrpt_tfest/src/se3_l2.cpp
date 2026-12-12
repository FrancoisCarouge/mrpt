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

#include <mrpt/poses/CPose3D.h>
#include <mrpt/poses/CPose3DQuat.h>
#include <mrpt/tfest/se3.h>

#include <Eigen/Dense>

#include "typed_tfest.h"

using namespace mrpt;
using namespace mrpt::tfest;
using namespace mrpt::poses;
using namespace mrpt::math;
using namespace std;

// "Closed-form solution of absolute orientation using unit quaternions", BKP
// Horn, Journal of the Optical Society of America, 1987.
// Algorithm:
// 0. Preliminary
//		pLi = { pLix, pLiy, pLiz }
//		pRi = { pRix, pRiy, pRiz }
// -------------------------------------------------------
// 1. Find the centroids of the two sets of measurements:
//		ct_others = (1/n)*sum{i}( pLi )		ct_others = { cLx, cLy, cLz }
//		ct_this = (1/n)*sum{i}( pRi )		ct_this = { cRx, cRy, cRz }
//
// 2. Subtract centroids from the point coordinates:
//		pLi' = pLi - ct_others					pLi' = { pLix', pLiy', pLiz' }
//		pRi' = pRi - ct_this					pRi' = { pRix', pRiy', pRiz' }
//
// 3. For each pair of coordinates (correspondences) compute the nine possible
// products:
//		pi1 = pLix'*pRix'		pi2 = pLix'*pRiy'		pi3 = pLix'*pRiz'
//		pi4 = pLiy'*pRix'		pi5 = pLiy'*pRiy'		pi6 = pLiy'*pRiz'
//		pi7 = pLiz'*pRix'		pi8 = pLiz'*pRiy'		pi9 = pLiz'*pRiz'
//
// 4. Compute S components:
//		Sxx = sum{i}( pi1 )		Sxy = sum{i}( pi2 )		Sxz = sum{i}( pi3 )
//		Syx = sum{i}( pi4 )		Syy = sum{i}( pi5 )		Syz = sum{i}( pi6 )
//		Szx = sum{i}( pi7 )		Szy = sum{i}( pi8 )		Szz = sum{i}( pi9 )
//
// 5. Compute N components:
//			[ Sxx+Syy+Szz	Syz-Szy			Szx-Sxz			Sxy-Syx		 ]
//			[ Syz-Szy		Sxx-Syy-Szz		Sxy+Syx			Szx+Sxz		 ]
//		N = [ Szx-Sxz		Sxy+Syx			-Sxx+Syy-Szz	Syz+Szy		 ]
//			[ Sxy-Syx		Szx+Sxz			Syz+Szy			-Sxx-Syy+Szz ]
//
// 6. Rotation represented by the quaternion eigenvector correspondent to the
// higher eigenvalue of N
//
// 7. Scale computation (symmetric expression)
//		s = sqrt( sum{i}( square(std::abs(pRi')) / sum{i}(
// square(std::abs(pLi')) ) )
//
// 8. Translation computation (distance between the Right centroid and the
// scaled and rotated Left centroid)
//		t = ct_this-sR(ct_others)

/*---------------------------------------------------------------
          se3_l2  (old "HornMethod()")
  ---------------------------------------------------------------*/
namespace
{
/** The points of the untyped ones, in metres. */
template <typename Points>
std::vector<typed::Point> typed_points(const Points& points)
{
  std::vector<typed::Point> result(points.size());
  for (size_t i = 0; i < points.size(); i++)
  {
    result[i] = {
        typed::metres(points[i].x), typed::metres(points[i].y), typed::metres(points[i].z)};
  }
  return result;
}

bool se3_l2_internal(
    std::vector<typed::Point>& points_this,   // IN/OUT: It gets modified!
    std::vector<typed::Point>& points_other,  // IN/OUT: It gets modified!
    mrpt::poses::CPose3DQuat& out_transform,
    double& out_scale,
    bool forceScaleToUnity)
{
  MRPT_START

  using mp_units::one;
  using mp_units::si::metre;
  using typed::squared;

  ASSERT_EQUAL_(points_this.size(), points_other.size());

  // Compute the centroids
  typed::Point ct_others{};
  typed::Point ct_this{};
  const size_t nMatches = points_this.size();

  if (nMatches < 3)
  {
    return false;  // Nothing we can estimate without 3 points!!
  }

  for (size_t i = 0; i < nMatches; i++)
  {
    ct_others.x += points_other[i].x;
    ct_others.y += points_other[i].y;
    ct_others.z += points_other[i].z;
    ct_this.x += points_this[i].x;
    ct_this.y += points_this[i].y;
    ct_this.z += points_this[i].z;
  }

  const double F = 1.0 / static_cast<double>(nMatches);
  ct_others.x *= F;
  ct_others.y *= F;
  ct_others.z *= F;
  ct_this.x *= F;
  ct_this.y *= F;
  ct_this.z *= F;

  // The cross-covariance of the centred points, m²: S[i][j] sums the i-th coordinate of the other
  // points times the j-th of these.
  typed::Area S[3][3]{};

  // Subtract the centroid and compute the S matrix of cross products
  for (size_t i = 0; i < nMatches; i++)
  {
    typed::Point& t = points_this[i];
    typed::Point& o = points_other[i];
    t.x -= ct_this.x;
    t.y -= ct_this.y;
    t.z -= ct_this.z;
    o.x -= ct_others.x;
    o.y -= ct_others.y;
    o.z -= ct_others.z;

    S[0][0] += o.x * t.x;
    S[0][1] += o.x * t.y;
    S[0][2] += o.x * t.z;
    S[1][0] += o.y * t.x;
    S[1][1] += o.y * t.y;
    S[1][2] += o.y * t.z;
    S[2][0] += o.z * t.x;
    S[2][1] += o.z * t.y;
    S[2][2] += o.z * t.z;
  }

  // Construct the N matrix, symmetric, m²
  const typed::Area N01 = S[1][2] - S[2][1];
  const typed::Area N02 = S[2][0] - S[0][2];
  const typed::Area N03 = S[0][1] - S[1][0];
  const typed::Area N12 = S[0][1] + S[1][0];
  const typed::Area N13 = S[2][0] + S[0][2];
  const typed::Area N23 = S[1][2] + S[2][1];
  typed::HornMatrix N;
  N.at<0, 0>(S[0][0] + S[1][1] + S[2][2]);
  N.at<0, 1>(N01);
  N.at<0, 2>(N02);
  N.at<0, 3>(N03);
  N.at<1, 0>(N01);
  N.at<1, 1>(S[0][0] - S[1][1] - S[2][2]);
  N.at<1, 2>(N12);
  N.at<1, 3>(N13);
  N.at<2, 0>(N02);
  N.at<2, 1>(N12);
  N.at<2, 2>(-S[0][0] + S[1][1] - S[2][2]);
  N.at<2, 3>(N23);
  N.at<3, 0>(N03);
  N.at<3, 1>(N13);
  N.at<3, 2>(N23);
  N.at<3, 3>(-S[0][0] - S[1][1] + S[2][2]);

  // q is the quaternion correspondent to the greatest eigenvector of the N
  // matrix (last column in Z). The decomposition runs on the values in m²: the eigenvectors have
  // no unit, and the eigenvalues, in m², are only ordered.
  CMatrixDouble44 Z;
  vector<double> eigvals;
  typed::untyped(N).eig_symmetric(Z, eigvals, true /*sorted*/);

  auto v = CVectorFixedDouble<4>(Z.col(3).eval());

  ASSERTDEB_(fabs(sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) - 1.0) < 0.1);

  // Make q_r > 0
  if (v[0] < 0)
  {
    v[0] *= -1;
    v[1] *= -1;
    v[2] *= -1;
    v[3] *= -1;
  }

  // out_transform: Create a pose rotation with the quaternion
  for (unsigned int i = 0; i < 4; i++)
  {  // insert the quaternion part
    out_transform[i + 3] = v[i];
  }

  // Compute scale
  typed::Ratio s;
  if (forceScaleToUnity)
  {
    s = 1.0 * one;  // Enforce scale to be 1
  }
  else
  {
    typed::Area num{};
    typed::Area den{};
    for (size_t i = 0; i < nMatches; i++)
    {
      num += squared(points_other[i].x) + squared(points_other[i].y) + squared(points_other[i].z);
      den += squared(points_this[i].x) + squared(points_this[i].y) + squared(points_this[i].z);
    }  // end-for

    // The scale (this = s * R * other + t):
    s = mp_units::sqrt(den / num);
  }

  TPoint3D pp;
  out_transform.composePoint(
      ct_others.x.numerical_value_in(metre), ct_others.y.numerical_value_in(metre),
      ct_others.z.numerical_value_in(metre), pp.x, pp.y, pp.z);

  out_transform[0] = (ct_this.x - typed::metres(pp.x) * s).numerical_value_in(metre);  // X
  out_transform[1] = (ct_this.y - typed::metres(pp.y) * s).numerical_value_in(metre);  // Y
  out_transform[2] = (ct_this.z - typed::metres(pp.z) * s).numerical_value_in(metre);  // Z

  out_scale = s.numerical_value_in(one);  // return scale
  return true;

  MRPT_END
}  // end se3_l2_internal()

}  // namespace

bool tfest::se3_l2(
    const std::vector<mrpt::math::TPoint3D>& in_points_this,
    const std::vector<mrpt::math::TPoint3D>& in_points_other,
    mrpt::poses::CPose3DQuat& out_transform,
    double& out_scale,
    bool forceScaleToUnity)
{
  // make a copy because we need it anyway to subtract the centroid and to
  // provide a unified interface to TMatchingList API
  std::vector<typed::Point> points_this = typed_points(in_points_this);
  std::vector<typed::Point> points_other = typed_points(in_points_other);

  return se3_l2_internal(points_this, points_other, out_transform, out_scale, forceScaleToUnity);
}

namespace
{
/** The global and local points of the pairs, in metres. */
template <typename Pairs>
bool se3_l2_pairs(
    const Pairs& corrs,
    mrpt::poses::CPose3DQuat& out_transform,
    double& out_scale,
    bool forceScaleToUnity)
{
  // Transform data types:
  const size_t N = corrs.size();
  std::vector<typed::Point> points_this(N);
  std::vector<typed::Point> points_other(N);
  for (size_t i = 0; i < N; i++)
  {
    points_this[i] = {
        typed::metres(corrs[i].global.x), typed::metres(corrs[i].global.y),
        typed::metres(corrs[i].global.z)};
    points_other[i] = {
        typed::metres(corrs[i].local.x), typed::metres(corrs[i].local.y),
        typed::metres(corrs[i].local.z)};
  }

  return se3_l2_internal(points_this, points_other, out_transform, out_scale, forceScaleToUnity);
}
}  // namespace

bool tfest::se3_l2(
    const mrpt::tfest::TMatchingPairList& corrs,
    mrpt::poses::CPose3DQuat& out_transform,
    double& out_scale,
    bool forceScaleToUnity)
{
  return se3_l2_pairs(corrs, out_transform, out_scale, forceScaleToUnity);
}

bool tfest::se3_l2(
    const mrpt::tfest::TMatchingPairList_d& corrs,
    mrpt::poses::CPose3DQuat& out_transform,
    double& out_scale,
    bool forceScaleToUnity)
{
  return se3_l2_pairs(corrs, out_transform, out_scale, forceScaleToUnity);
}
