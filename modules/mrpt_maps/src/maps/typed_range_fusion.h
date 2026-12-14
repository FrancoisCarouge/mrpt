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

/** The range fusion of a beacon's position: an extended Kalman filter of the
 * position [m] from one range [m], over the Kalman, TypedLinearAlgebra, and
 * SparseLinearAlgebra libraries with mp-units elements, through MRPT's adapter
 * of the libraries. Private to mrpt_maps. */
#pragma once

#include <mrpt/math/typed_kalman.h>

#include <cmath>
#include <concepts>
#include <cstddef>
#include <type_traits>

namespace mrpt::maps::typed_range
{
using mrpt::math::typed_linear_algebra::Length;
using mrpt::math::typed_linear_algebra::Ratio;

/** The beacon's position. */
using State = fcarouge::typed_column_vector<
    fcarouge::sparse_matrix<double, fcarouge::sparse::dense<3, 1>>,
    Length,
    Length,
    Length>;
/** The range to the beacon. */
using Output = fcarouge::
    typed_column_vector<fcarouge::sparse_matrix<double, fcarouge::sparse::dense<1, 1>>, Length>;
/** The position's covariance [m²]. */
using Covariance = fcarouge::typed_matrix<
    fcarouge::sparse_matrix<double, fcarouge::sparse::dense<3, 3>>,
    typename State::row_indexes,
    typename State::row_indexes>;
using OutputModel = fcarouge::kalman_filter::internal::evaluate<
    fcarouge::kalman_filter::internal::quotient<Output, State>>;

/** The range from the sensor at (sx, sy, sz) to the beacon at x. */
struct range
{
  Output operator()(const State& x, const Length& sx, const Length& sy, const Length& sz) const
  {
    const Length dx{x.at<0>() - sx};
    const Length dy{x.at<1>() - sy};
    const Length dz{x.at<2>() - sz};
    const double r2 =
        (dx * dx + dy * dy + dz * dz).numerical_value_in(mp_units::si::metre * mp_units::si::metre);
    return Output{std::sqrt(r2) * mp_units::si::metre};
  }
};

/** The range's Jacobian H: the unit vector from the sensor to the beacon [1]. */
struct range_jacobian
{
  OutputModel operator()(const State& x, const Length& sx, const Length& sy, const Length& sz) const
  {
    const Length r{range{}(x, sx, sy, sz).at<>()};
    OutputModel h{};
    h.at<0>((x.at<0>() - sx) / r);
    h.at<1>((x.at<1>() - sy) / r);
    h.at<2>((x.at<2>() - sz) / r);
    return h;
  }
};

inline auto make_filter()
{
  using namespace fcarouge;
  return kalman{
      state{State{}}, output<Output>, estimate_uncertainty{Covariance{}},
      // never predicted: the factory's configurations of an extended filter take one
      process_uncertainty{Covariance{}}, output_uncertainty{Length{} * Length{}},
      output_model{range_jacobian{}}, observation{range{}}, update_types<Length, Length, Length>,
      // the covariance corrected as (I - K H) P, as before
      simple_form};
}

/** The fusion's result: the corrected position and covariance, and the innovation [m] and its
 * variance [m²] for the weight of a mixture's mode. */
struct fusion
{
  double mean[3];
  double cov[3][3];
  double innovation;
  double innovation_variance;
};

/** Fuses the range `sensed_range` [m] of variance `range_variance` [m²] measured from `sensor` into
 * the beacon at `mean` of covariance `cov`. */
template <typename Point, typename Matrix33>
fusion fuse_range(
    const Point& mean,
    const Matrix33& cov,
    const Point& sensor,
    double sensed_range,
    double range_variance)
{
  using mp_units::si::metre;
  constexpr auto square_metre = metre * metre;
  auto filter = make_filter();
  filter.x(State{mean.x() * metre, mean.y() * metre, mean.z() * metre});
  Covariance p{};
  [&]<std::size_t... Index>(std::index_sequence<Index...>)
  {
    (p.at<Index / 3, Index % 3>(cov(Index / 3, Index % 3) * square_metre), ...);
  }
  (std::make_index_sequence<9>{});
  filter.p(p);
  filter.r(range_variance * square_metre);
  filter.update(sensor.x() * metre, sensor.y() * metre, sensor.z() * metre, sensed_range * metre);

  fusion result{};
  result.mean[0] = filter.x().at<0>().numerical_value_in(metre);
  result.mean[1] = filter.x().at<1>().numerical_value_in(metre);
  result.mean[2] = filter.x().at<2>().numerical_value_in(metre);
  [&]<std::size_t... Index>(std::index_sequence<Index...>)
  {
    ((result.cov[Index / 3][Index % 3] =
          filter.p().at<Index / 3, Index % 3>().numerical_value_in(square_metre)),
     ...);
  }
  (std::make_index_sequence<9>{});
  result.innovation = Length{filter.y()}.numerical_value_in(metre);
  result.innovation_variance = (Length{} * Length{} + filter.s()).numerical_value_in(square_metre);
  return result;
}
}  // namespace mrpt::maps::typed_range
