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

// MRPT's one adapter of the typed linear algebra, TypedLinearAlgebra over SparseLinearAlgebra
// storage with mp-units elements, shared by every module that types its linear algebra. Every
// translation unit of a program sees the same specializations of the libraries' customization
// points: two modules linked into one program with different sets would give one specialization
// two definitions. Header only, and included only by the modules' sources: a module that includes
// it links mp-units, TypedLinearAlgebra, and SparseLinearAlgebra privately; MRPT's public
// interfaces keep their untyped matrices. The Kalman filter's customizations are in
// <mrpt/math/typed_kalman.h>.

#include <mrpt/math/CMatrixFixed.h>

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

#include "fcarouge/sparse_linear_algebra.hpp"
#include "fcarouge/typed_linear_algebra.hpp"
#include "mp-units/framework/quantity.h"
#include "mp-units/systems/si.h"

namespace fcarouge
{
/** A quantity element is stored as its numerical value in its own unit, and a stored value is read
 * back as a quantity of that unit. */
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
/// `quantity * value` tests the matrix as a representation, `matrix * mag<1>`, which fails to
/// compile inside the typed linear algebra instead of declining. Every typed matrix here holds
/// quantities.
template <typename Matrix, typename RowIndexes, typename ColumnIndexes>
inline constexpr bool
    mp_units::disable_representation<fcarouge::typed_matrix<Matrix, RowIndexes, ColumnIndexes>>{
        true};

namespace mrpt::math::typed_linear_algebra
{
template <auto Reference>
using Quantity = mp_units::quantity<Reference, double>;
using Length = Quantity<mp_units::si::metre>;
using Area = Quantity<mp_units::si::metre * mp_units::si::metre>;
using Angle = Quantity<mp_units::si::radian>;
using Ratio = Quantity<mp_units::one>;

/** The pattern of a dense matrix. */
template <std::size_t Rows, std::size_t Columns>
inline constexpr fcarouge::sparse::pattern dense{fcarouge::sparse::dense<Rows, Columns>};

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
}  // namespace mrpt::math::typed_linear_algebra
