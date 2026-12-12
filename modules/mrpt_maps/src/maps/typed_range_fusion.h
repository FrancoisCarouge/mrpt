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
 * SparseLinearAlgebra libraries with mp-units elements. Private to mrpt_maps:
 * its own adapter of the libraries, as mrpt_poses has its own. */
#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <type_traits>

#include "fcarouge/kalman.hpp"
#include "fcarouge/sparse_linear_algebra.hpp"
#include "fcarouge/typed_linear_algebra.hpp"
#include "mp-units/framework/quantity.h"
#include "mp-units/systems/si.h"

namespace fcarouge
{
/** MRPT's adapter of the typed linear algebra to mp-units elements: a quantity element is stored as
 * its numerical value in its own unit, and a stored value is read back as a quantity of that unit.
 */
template <typename To, mp_units::Quantity From>
struct element_caster<To, From>
{
  [[nodiscard]] static constexpr auto operator()(From value) -> To
  {
    static_assert(std::same_as<typename From::rep, std::remove_cvref_t<To>>);
    return value.numerical_value_in(From::unit);
  }
};

template <mp_units::Quantity To, typename From>
struct element_caster<To, From>
{
  [[nodiscard]] static constexpr auto operator()(From value) -> To
  {
    static_assert(std::same_as<typename To::rep, std::remove_cvref_t<From>>);
    return value * To::reference;
  }
};

/** A quantity reference cannot be materialized out of a stored number: a reference read gives a
 * constant value, so that an assignment through it, a write that would be lost, does not compile.
 */
template <mp_units::Quantity To, typename From>
struct element_caster<To&, From&>
{
  [[nodiscard]] static constexpr auto operator()(From value) -> const To
  {
    static_assert(std::same_as<typename To::rep, std::remove_cvref_t<From>>);
    return value * To::reference;
  }
};

/** Kalman names the matrices of a filter by dividing its column vectors, H = output / state, a
 * division SparseLinearAlgebra rejects for a non-square denominator. Declared only: it names the
 * type, and a run-time use fails to link. */
template <typename Type, auto Lhs, auto Rhs>
requires(Lhs.columns == 1 && Rhs.columns == 1 && Rhs.rows > 1) auto operator/(
    const sparse_matrix<Type, Lhs>&, const sparse_matrix<Type, Rhs>&)
    -> sparse_matrix<Type, sparse::dense<Lhs.rows, Rhs.rows>>;
}  // namespace fcarouge

/// A typed matrix of quantities is never a quantity's representation: without this, mp-units'
/// `quantity * value` tests the matrix as a representation, `matrix * mag<1>`, which fails to
/// compile inside the typed linear algebra instead of declining. Every typed matrix here holds
/// quantities.
template <typename Matrix, typename RowIndexes, typename ColumnIndexes>
inline constexpr bool
    mp_units::disable_representation<fcarouge::typed_matrix<Matrix, RowIndexes, ColumnIndexes>>{
        true};

namespace fcarouge::kalman_filter::internal
{
/** The transpose of a SparseLinearAlgebra storage, through its free transposed(). */
template <typename Type, auto Pattern>
struct transposes<sparse_matrix<Type, Pattern>>
{
  [[nodiscard]] static constexpr auto operator()(const sparse_matrix<Type, Pattern>& value)
  {
    return transposed(value);
  }
};

/** The transpose of a typed matrix: the transposed storage, the indexes exchanged. */
template <typename Matrix, typename RowIndexes, typename ColumnIndexes>
struct transposes<typed_matrix<Matrix, RowIndexes, ColumnIndexes>>
{
  [[nodiscard]] static constexpr auto operator()(
      const typed_matrix<Matrix, RowIndexes, ColumnIndexes>& value)
  {
    return typed_matrix<evaluate<transpose<Matrix>>, ColumnIndexes, RowIndexes>{t(value.data())};
  }
};

/** The zero matrix of a SparseLinearAlgebra storage: zero initialized. */
template <typename Type, auto Pattern>
inline constexpr sparse_matrix<Type, Pattern> zero<sparse_matrix<Type, Pattern>>{};

/** The one matrix of a SparseLinearAlgebra storage: ones on its stored diagonal. */
template <typename Type, auto Pattern>
inline constexpr sparse_matrix<Type, Pattern> one<sparse_matrix<Type, Pattern>>{
    []
    {
      sparse_matrix<Type, Pattern> value;
      for (std::size_t i{0}; i < Pattern.rows && i < Pattern.columns; ++i)
      {
        if (Pattern.stores(i, i)) value.data()[Pattern.index_of(i, i)] = Type{1};
      }
      return value;
    }()};

/** The zero and one typed matrices, of the zero and one storages. */
template <typename Matrix, typename RowIndexes, typename ColumnIndexes>
inline constexpr typed_matrix<Matrix, RowIndexes, ColumnIndexes>
    zero<typed_matrix<Matrix, RowIndexes, ColumnIndexes>>{zero<Matrix>};

template <typename Matrix, typename RowIndexes, typename ColumnIndexes>
inline constexpr typed_matrix<Matrix, RowIndexes, ColumnIndexes>
    one<typed_matrix<Matrix, RowIndexes, ColumnIndexes>>{one<Matrix>};

/** The one of a quantity: a single output's variance and gain. */
template <typename Representation, auto Reference>
inline constexpr mp_units::quantity<Reference, Representation>
    one<mp_units::quantity<Reference, Representation>>{Representation{1}, Reference};
}  // namespace fcarouge::kalman_filter::internal

namespace mrpt::maps::typed_range
{
using Length = mp_units::quantity<mp_units::si::metre, double>;
using Ratio = mp_units::quantity<mp_units::one, double>;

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
