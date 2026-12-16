/* SPDX-FileCopyrightText: Copyright (c) 2026, the adamantine authors.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */

#define BOOST_TEST_MODULE RawOutput

#include <PostProcessor.hh>

#include <deal.II/distributed/tria.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/grid/grid_generator.h>

#include <filesystem>

#include "main.cc"
#ifdef ADAMANTINE_WITH_ADIOS2
#include <adios2.h>
#endif

BOOST_AUTO_TEST_CASE(coupled_raw_output_empty_rank)
{
#ifdef ADAMANTINE_WITH_ADIOS2
  auto const communicator = MPI_COMM_WORLD;
  auto const rank = dealii::Utilities::MPI::this_mpi_process(communicator);
  auto const size = dealii::Utilities::MPI::n_mpi_processes(communicator);
  dealii::parallel::distributed::Triangulation<2> triangulation(communicator);
  dealii::GridGenerator::hyper_rectangle(
      triangulation, dealii::Point<2>(0., 0.), dealii::Point<2>(2., 3.));
  dealii::DoFHandler<2> thermal(triangulation), mechanical(triangulation),
      material(triangulation);
  thermal.distribute_dofs(dealii::FE_Q<2>(1));
  mechanical.distribute_dofs(dealii::FESystem<2>(dealii::FE_Q<2>(1), 2));
  material.distribute_dofs(dealii::FE_DGQ<2>(0));
  auto solution = [&](dealii::DoFHandler<2> const &handler)
  {
    dealii::LA::distributed::Vector<double> vector;
    vector.reinit(handler.locally_owned_dofs(),
                  dealii::DoFTools::extract_locally_relevant_dofs(handler),
                  communicator);
    for (auto i : handler.locally_owned_dofs())
      vector[i] = 1. + std::ldexp(static_cast<double>(i + 1), -40);
    return vector;
  };
  auto temperature = solution(thermal);
  auto displacement = solution(mechanical);
  Kokkos::View<double **, Kokkos::LayoutRight,
               adamantine::PostProcessor<2>::kokkos_host>
      state("state", 1, triangulation.n_locally_owned_active_cells());
  std::unordered_map<dealii::types::global_dof_index, unsigned int> dofs_map;
  std::vector<dealii::types::global_dof_index> indices(1);
  unsigned int column = 0;
  for (auto const &cell : material.active_cell_iterators())
    if (cell->is_locally_owned())
    {
      cell->get_dof_indices(indices);
      dofs_map.emplace(indices[0], column);
      state(0, column++) = 1.;
    }
  std::vector<std::vector<dealii::SymmetricTensor<2, 2>>> stress(
      triangulation.n_active_cells(),
      std::vector<dealii::SymmetricTensor<2, 2>>(4));
  std::vector<std::vector<double>> equivalent(
      triangulation.n_active_cells(),
      std::vector<double>{0.125, 0.25, 0.375, 0.5});
  for (auto &cell_stress : stress)
    for (auto &tensor : cell_stress)
      tensor[0][0] = 2.;

  std::string const prefix = "raw_mpi_" + std::to_string(size);
  boost::property_tree::ptree database;
  database.put("filename_prefix", prefix);
  database.put("thermal_output", true);
  database.put("thermal_quadrature", "lobatto");
  database.put("mechanical_output", true);
  database.put("adios2_raw_output", true);
  adamantine::PostProcessor<2> processor(communicator, database, thermal,
                                         mechanical);
  processor.write_output(0, 0.5, temperature, displacement, stress, equivalent,
                         state, dofs_map, material);
  processor.write_pvd();
  auto const filename = prefix + ".0." + std::to_string(rank) + ".raw.bp";
  BOOST_REQUIRE(std::filesystem::exists(filename));
  adios2::ADIOS adios(MPI_COMM_SELF);
  auto io = adios.DeclareIO("read");
  auto reader = io.Open(filename, adios2::Mode::Read);
  BOOST_REQUIRE(reader.BeginStep() == adios2::StepStatus::OK);
  std::uint64_t n_cells = 0;
  auto count = io.InquireVariable<std::uint64_t>("mechanical/n_cells");
  BOOST_REQUIRE(count);
  reader.Get(count, n_cells, adios2::Mode::Sync);
  BOOST_CHECK_EQUAL(n_cells, triangulation.n_locally_owned_active_cells());
  BOOST_CHECK_EQUAL(dealii::Utilities::MPI::sum(n_cells, communicator), 1);
  if (n_cells > 0)
  {
    for (auto const &name : {"thermal", "mechanical"})
    {
      auto ids =
          io.InquireVariable<std::uint64_t>(std::string(name) + "/dof_indices");
      auto coefficients =
          io.InquireVariable<double>(std::string(name) + "/coefficients");
      BOOST_REQUIRE(ids);
      BOOST_REQUIRE(coefficients);
      std::vector<std::uint64_t> dofs;
      std::vector<double> values;
      reader.Get(ids, dofs, adios2::Mode::Sync);
      reader.Get(coefficients, values, adios2::Mode::Sync);
      auto points_var =
          io.InquireVariable<double>(std::string(name) + "/quadrature_points");
      auto weights_var =
          io.InquireVariable<double>(std::string(name) + "/quadrature_JxW");
      BOOST_REQUIRE(points_var);
      BOOST_REQUIRE(weights_var);
      std::vector<double> points, weights;
      reader.Get(points_var, points, adios2::Mode::Sync);
      reader.Get(weights_var, weights, adios2::Mode::Sync);
      BOOST_REQUIRE_EQUAL(points.size(), 8);
      BOOST_REQUIRE_EQUAL(weights.size(), 4);
      for (auto weight : weights)
        BOOST_CHECK_CLOSE(weight, 1.5, 1.e-10);
      for (std::size_t q = 0; q < points.size(); ++q)
      {
        double const coordinate = points[q] / (q % 2 == 0 ? 2. : 3.);
        if (std::string(name) == "thermal")
          BOOST_CHECK(coordinate == 0. || coordinate == 1.);
        else
          BOOST_CHECK_CLOSE(std::abs(coordinate - 0.5), 0.5 / std::sqrt(3.),
                            1.e-10);
      }
      BOOST_REQUIRE_EQUAL(dofs.size(), values.size());
      for (std::size_t i = 0; i < values.size(); ++i)
        BOOST_CHECK_EQUAL(
            values[i], 1. + std::ldexp(static_cast<double>(dofs[i] + 1), -40));
    }
  }
  else
    BOOST_CHECK(!io.InquireVariable<double>("mechanical/coefficients"));
  reader.EndStep();
  reader.Close();
  std::filesystem::remove_all(filename);
  std::filesystem::remove(prefix + ".0." + std::to_string(rank) + ".vtu");
  MPI_Barrier(communicator);
  if (rank == 0)
  {
    std::filesystem::remove(prefix + ".0.pvtu");
    std::filesystem::remove(prefix + ".pvd");
  }
#else
  BOOST_TEST_MESSAGE("Raw output requires ADIOS2 support.");
#endif
}
