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

// Units of the closed-form SE(2) and SE(3) fits of matched points: every point, sum, and moment
// carries its unit, and the SE(2) estimate's covariance is a typed matrix whose units state what
// "normalized" means. Private to mrpt_tfest, with its own adapter of the libraries, as mrpt_poses
// and mrpt_maps have theirs: the public interfaces keep their untyped poses and matrices.

#include <mrpt/math/CMatrixFixed.h>

#include <cmath>
#include <concepts>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include "fcarouge/sparse_linear_algebra.hpp"
#include "fcarouge/typed_linear_algebra.hpp"
#include "mp-units/framework/quantity.h"
#include "mp-units/math.h"
#include "mp-units/systems/si.h"
#include "mp-units/systems/si/math.h"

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
}  // namespace fcarouge

/// A typed matrix of quantities is never a quantity's representation: without this, mp-units'
/// `quantity * value` tests the matrix as a representation, which fails to compile inside the typed
/// linear algebra instead of declining.
template <typename Matrix, typename RowIndexes, typename ColumnIndexes>
inline constexpr bool
    mp_units::disable_representation<fcarouge::typed_matrix<Matrix, RowIndexes, ColumnIndexes>>{
        true};

namespace mrpt::tfest::typed
{
template <auto Reference>
using Quantity = mp_units::quantity<Reference, double>;
using Length = Quantity<mp_units::si::metre>;
using Area = Quantity<mp_units::si::metre * mp_units::si::metre>;
using Angle = Quantity<mp_units::si::radian>;
using Ratio = Quantity<mp_units::one>;
/** The angle per unit of length of the points: the derivative of the rotation by a coordinate. */
using AnglePerLength = Quantity<mp_units::si::radian / mp_units::si::metre>;

/** The product of a quantity by itself. */
template <mp_units::Quantity Value>
[[nodiscard]] constexpr auto squared(const Value& value)
{
  return value * value;
}

/** The cosine and sine of an angle. mp-units' `si::cos` and `si::sin` return a quantity of a named
 * quantity specification, `possibly_negative(dimensionless)[one]`, which Clang 22 rejects. */
[[nodiscard]] inline Ratio cosine(const Angle angle)
{
  return std::cos(angle.numerical_value_in(mp_units::si::radian)) * mp_units::one;
}

[[nodiscard]] inline Ratio sine(const Angle angle)
{
  return std::sin(angle.numerical_value_in(mp_units::si::radian)) * mp_units::one;
}

/** The numerical value of a coordinate in metres, as stored by the untyped points. */
template <std::floating_point Coordinate>
[[nodiscard]] constexpr Length metres(const Coordinate value)
{
  return static_cast<double>(value) * mp_units::si::metre;
}

template <std::size_t Rows, std::size_t Columns>
inline constexpr fcarouge::sparse::pattern dense{fcarouge::sparse::dense<Rows, Columns>};

/** The covariance of a 2D pose (x, y, φ) divided by the variance of the points, in m²: the
 * "normalized" covariance of the SE(2) fit, 1 for the position, rad/m between the position and the
 * angle, and rad²/m² for the angle. Times the points' variance, it is the pose's covariance in m²,
 * m·rad, rad². */
using NormalizedPose2 = std::tuple<Ratio, Ratio, AnglePerLength>;
using NormalizedPose2Covariance = fcarouge::
    typed_matrix<fcarouge::sparse_matrix<double, dense<3, 3>>, NormalizedPose2, NormalizedPose2>;
using Pose2 = std::tuple<Length, Length, Angle>;
using Pose2Covariance =
    fcarouge::typed_matrix<fcarouge::sparse_matrix<double, dense<3, 3>>, Pose2, Pose2>;

/** The cross-covariance of two centred point sets, m², and Horn's symmetric matrix of its sums, m²:
 * its eigenvectors, the candidate quaternions, have no unit. */
using Point3 = std::tuple<Length, Length, Length>;
using CrossCovariance =
    fcarouge::typed_matrix<fcarouge::sparse_matrix<double, dense<3, 3>>, Point3, Point3>;
using HornIndexes = std::tuple<Length, Length, Length, Length>;
using HornMatrix =
    fcarouge::typed_matrix<fcarouge::sparse_matrix<double, dense<4, 4>>, HornIndexes, HornIndexes>;

/** A 3D point of quantities. */
struct Point
{
  Length x, y, z;
};

/** Each element of a typed matrix times a quantity, into the typed matrix of the products: the
 * elements' units are checked against those of the result. */
template <typename Result, typename Typed, mp_units::Quantity Factor>
[[nodiscard]] inline Result scaled(const Typed& value, const Factor& factor)
{
  static_assert(Result::rows == Typed::rows && Result::columns == Typed::columns);
  Result result;
  [&]<std::size_t... Index>(std::index_sequence<Index...>)
  {
    (result.template at<Index / Typed::columns, Index % Typed::columns>(
         value.template at<Index / Typed::columns, Index % Typed::columns>() * factor),
     ...);
  }
  (std::make_index_sequence<Typed::rows * Typed::columns>{});
  return result;
}

/** The untyped matrix of a typed one, each element in its own unit. */
template <typename Typed>
[[nodiscard]] inline auto untyped(const Typed& value)
{
  mrpt::math::CMatrixFixed<double, Typed::rows, Typed::columns> result;
  [&]<std::size_t... Index>(std::index_sequence<Index...>)
  {
    ((result(Index / Typed::columns, Index % Typed::columns) =
          value.template at<Index / Typed::columns, Index % Typed::columns>().numerical_value_in(
              fcarouge::tla::element_at<
                  Typed, Index / Typed::columns, Index % Typed::columns>::unit)),
     ...);
  }
  (std::make_index_sequence<Typed::rows * Typed::columns>{});
  return result;
}
}  // namespace mrpt::tfest::typed
