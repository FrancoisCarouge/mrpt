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

#include <mrpt/core/round.h>
#include <mrpt/math/utils.h>  // linspace()
#include <mrpt/poses/CPose3D.h>
#include <mrpt/poses/CPose3DQuat.h>
#include <mrpt/poses/Lie/SO.h>
#include <mrpt/random.h>
#include <mrpt/tfest/se3.h>

#include <iostream>
#include <numeric>

#include "typed_tfest.h"

using namespace mrpt;
using namespace mrpt::tfest;
using namespace mrpt::random;
using namespace mrpt::poses;
using namespace mrpt::math;
using namespace std;

namespace
{
using mp_units::one;
using mp_units::si::metre;
using mp_units::si::radian;
using typed::squared;

/** A 3D pose, with its angles, and a scale. */
struct pose_and_scale_t
{
  typed::Length x, y, z;
  typed::Angle yaw, pitch, roll;
  typed::Ratio scale;
};

pose_and_scale_t pose_and_scale(const CPose3D& pose, const double scale)
{
  return {pose.x() * metre,      pose.y() * metre,     pose.z() * metre, pose.yaw() * radian,
          pose.pitch() * radian, pose.roll() * radian, scale * one};
}

/** The distance between two poses and scales, as one number: it weighs a metre, a radian, and a
 * scale of one alike. The original summed the squares of the three units without saying so. */
typed::Ratio mixed_distance(const pose_and_scale_t& a, const pose_and_scale_t& b)
{
  constexpr typed::Length per_metre = 1.0 * metre;
  constexpr typed::Angle per_radian = 1.0 * radian;
  return mp_units::sqrt(
      squared((a.x - b.x) / per_metre) + squared((a.y - b.y) / per_metre) +
      squared((a.z - b.z) / per_metre) + squared((a.yaw - b.yaw) / per_radian) +
      squared((a.pitch - b.pitch) / per_radian) + squared((a.roll - b.roll) / per_radian) +
      squared(a.scale - b.scale));
}
}  // namespace

/*---------------------------------------------------------------
             se3_l2_robust
  ---------------------------------------------------------------*/
bool tfest::se3_l2_robust(
    const mrpt::tfest::TMatchingPairList& in_correspondences,
    const TSE3RobustParams& params,
    TSE3RobustResult& results)
{
  MRPT_START

  const size_t nCorrs = in_correspondences.size();

  // -------------------------------------------
  // RANSAC parameters
  // -------------------------------------------
  // Minimum error achieved so far
  typed::Ratio min_err = std::numeric_limits<double>::max() * one;
  size_t max_size = 0;  // Maximum size of the consensus set so far
  double scale;         // Output scale

  // Minimum number of points to fit the model
  const size_t n = params.ransac_minSetSize;
  // Minimum number of points to be considered a good set
  const size_t d = mrpt::round(static_cast<double>(nCorrs) * params.ransac_maxSetSizePct);
  // Maximum number of iterations
  const size_t maxIters = params.ransac_nmaxSimulations;

  ASSERTMSG_(
      d >= n,
      "Minimum number of points to be considered a good set is < Minimum "
      "number of points to fit the model");

  // -------------------------------------------
  // MAIN loop
  // -------------------------------------------
  for (size_t iterations = 0; iterations < maxIters; iterations++)
  {
    if (params.verbose)
    {
      std::cout << "[tfest::se3_l2_robust] Iteration " << (iterations + 1) << "/" << maxIters
                << "\n";
    }

    // Generate maybe inliers
    const auto rub = mrpt::math::linspace<uint32_t>(
        0, static_cast<uint32_t>(nCorrs - 1), static_cast<uint32_t>(nCorrs));
    const auto mbSet = getRandomGenerator().permuteVector(rub);

    std::vector<uint32_t> cSet;  // consensus set

    // Compute first inliers output
    TMatchingPairList mbInliers;
    mbInliers.reserve(n);
    // Number of entries of mbSet consumed while picking the initial subset:
    size_t nConsumed = 0;
    for (; mbInliers.size() < n && nConsumed < nCorrs; nConsumed++)
    {
      const size_t i = nConsumed;
      const size_t idx = mbSet[i];

      // User-provided filter:
      if (params.user_individual_compat_callback)
      {
        mrpt::tfest::TPotentialMatch pm;
        pm.idx_this = in_correspondences[idx].globalIdx;
        pm.idx_other = in_correspondences[idx].localIdx;
        if (!params.user_individual_compat_callback(pm))
        {
          continue;  // Skip this one!
        }
      }

      mbInliers.push_back(in_correspondences[idx]);
      cSet.push_back(static_cast<uint32_t>(idx));
    }

    // Check minimum number:
    if (cSet.size() < n)
    {
      if (params.verbose)
      {
        std::cerr << "[tfest::se3_l2_robust] Iter " << iterations
                  << ": It was not possible to find the min no of "
                     "(compatible) matching pairs.\n";
      }
      continue;  // Try again
    }

    CPose3DQuat mbOutQuat;
    bool res = mrpt::tfest::se3_l2(mbInliers, mbOutQuat, scale, params.forceScaleToUnity);
    if (!res)
    {
      std::cerr << "[tfest::se3_l2_robust] tfest::se3_l2() returned "
                   "false for tentative subset during RANSAC "
                   "iteration!\n";
      continue;
    }

    // Maybe inliers Output
    const CPose3D mbOut = CPose3D(mbOutQuat);
    const pose_and_scale_t mbOut_vec = pose_and_scale(mbOut, scale);

    // Inner loop: for each point NOT in the maybe inliers
    for (size_t k = nConsumed; k < nCorrs; k++)
    {
      const size_t idx = mbSet[k];

      // User-provided filter:
      if (params.user_individual_compat_callback)
      {
        mrpt::tfest::TPotentialMatch pm;
        pm.idx_this = in_correspondences[idx].globalIdx;
        pm.idx_other = in_correspondences[idx].localIdx;
        if (!params.user_individual_compat_callback(pm))
        {
          continue;  // Skip this one!
        }
      }

      // Consensus set: Maybe inliers + new point
      CPose3DQuat csOutQuat;
      mbInliers.push_back(in_correspondences[idx]);  // Insert
      res = mrpt::tfest::se3_l2(mbInliers, csOutQuat, scale, params.forceScaleToUnity);
      mbInliers.erase(mbInliers.end() - 1);  // Erase

      if (!res)
      {
        std::cerr << "[tfest::se3_l2_robust] tfest::se3_l2() returned "
                     "false for tentative subset during RANSAC "
                     "iteration!\n";
        continue;
      }

      // Is this point a supporter of the initial inlier group?
      const CPose3D csOut = CPose3D(csOutQuat);

      const typed::Length linDist = mbOut.distanceTo(csOut) * metre;
      const typed::Angle angDist =
          mrpt::poses::Lie::SO<3>::log((csOut - mbOut).getRotationMatrix()).norm() * radian;
      const typed::Ratio scaleDist = mp_units::abs(mbOut_vec.scale - scale * one);

      if (linDist < params.ransac_threshold_lin * metre &&
          angDist < params.ransac_threshold_ang * radian &&
          scaleDist < params.ransac_threshold_scale * one)
      {
        // Inlier detected -> add to the inlier list
        cSet.push_back(static_cast<uint32_t>(idx));
      }
      else
      {
        // std::cout << " It " << iterations << " - RANSAC Outlier Detected:
        // " << k << "\n";
      }
    }  // end 'inner' for

    // Test cSet size
    if (cSet.size() >= d)
    {
      // Good set of points found
      TMatchingPairList cSetInliers;
      cSetInliers.resize(cSet.size());
      for (size_t m = 0; m < cSet.size(); m++)
      {
        cSetInliers[m] = in_correspondences[cSet[m]];
      }

      // Compute output: Consensus Set + Initial Inliers Guess
      CPose3DQuat cIOutQuat;
      res = mrpt::tfest::se3_l2(
          cSetInliers, cIOutQuat, scale,
          params.forceScaleToUnity);  // Compute output
      ASSERTMSG_(
          res,
          "tfest::se3_l2() returned false for tentative subset during "
          "RANSAC iteration!");

      // Compute error for consensus_set
      const CPose3D cIOut = CPose3D(cIOutQuat);
      const typed::Ratio err = mixed_distance(mbOut_vec, pose_and_scale(cIOut, scale));

      // Is the best set of points so far?
      if (err < min_err && cSet.size() >= max_size)
      {
        min_err = err;
        max_size = cSet.size();
        results.transformation = cIOutQuat;
        results.scale = scale;
        results.inliers_idx = cSet;
      }
      // printf(" - Consensus set size: %u - Error: %.6f\n", (unsigned
      // int)cSet.size(), err );
    }  // end if cSet.size() > d
    else
    {
      // printf(" - Consensus set size: %u - Not big enough!\n", (unsigned
      // int)cSet.size() );
    }
  }  // end 'iterations' for

  if (max_size == 0)
  {
    if (params.verbose)
    {
      std::cerr << "[se3_l2_robust] No solution found, maximum size is == 0!\n";
    }
    return false;
  }

  return true;
  MRPT_END
}
