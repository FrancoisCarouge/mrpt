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

#pragma once

#include <mrpt/core/config.h>  // MRPT_ARCH_INTEL_COMPATIBLE
#include <mrpt/tfest/TMatchingPair.h>

#include "typed_tfest.h"

namespace mrpt::tfest::internal
{
/** The moments of the matched points: their means, m, and Martinez's auxiliary sums, m². */
struct se2_l2_impl_return_t
{
  typed::Length mean_x_a, mean_y_a, mean_x_b, mean_y_b;
  typed::Area Ax, Ay;
};

#if MRPT_ARCH_INTEL_COMPATIBLE
extern se2_l2_impl_return_t se2_l2_impl_SSE2(const TMatchingPairList& in_correspondences);
#endif

/** A 2D pose of quantities. */
struct se2_pose_t
{
  typed::Length x, y;
  typed::Angle phi;
};

/** The SE(2) least squares fit of the matched points, and its covariance divided by the variance
 * of the points when asked for. False for fewer than two pairs, or a degenerate geometry when the
 * covariance is asked for. */
bool se2_l2_typed(
    const TMatchingPairList& in_correspondences,
    se2_pose_t& out_transformation,
    typed::NormalizedPose2Covariance* out_estimateCovariance);

}  // namespace mrpt::tfest::internal
