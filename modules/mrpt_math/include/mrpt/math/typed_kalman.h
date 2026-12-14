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

// The Kalman filter's customizations of MRPT's typed linear algebra adapter, for the modules whose
// filters are typed: the transpose, zero, and one of a storage, and the names of a filter's
// matrices. A module that includes it also links the Kalman library privately.

#include <mrpt/math/typed_linear_algebra.h>

#include <cstddef>

#include "fcarouge/kalman.hpp"

namespace fcarouge
{
/** Kalman names the matrices of a filter by dividing its column vectors, H = output / state, a
 * division SparseLinearAlgebra rejects for a non-square denominator. Declared only: it names the
 * type, and a run-time use fails to link. */
template <typename Type, auto Lhs, auto Rhs>
requires(Lhs.columns == 1 && Rhs.columns == 1 && Rhs.rows > 1) auto operator/(
    const sparse_matrix<Type, Lhs>&, const sparse_matrix<Type, Rhs>&)
    -> sparse_matrix<Type, sparse::dense<Lhs.rows, Rhs.rows>>;
}  // namespace fcarouge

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
