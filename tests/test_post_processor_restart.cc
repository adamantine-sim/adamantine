/* SPDX-FileCopyrightText: Copyright (c) 2026, the adamantine authors.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */
#define BOOST_TEST_MODULE PostProcessorRestart
#include <Geometry.hh>
#include <MaterialProperty.hh>
#include <PostProcessor.hh>

#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_q.h>

#include <filesystem>

#include "main.cc"

BOOST_AUTO_TEST_CASE(visualization_restart)
{
#ifdef ADAMANTINE_WITH_ADIOS2
  MPI_Comm communicator = MPI_COMM_WORLD;
  // Create the Geometry
  boost::property_tree::ptree geometry_database;
  geometry_database.put("import_mesh", false);
  geometry_database.put("length", 12);
  geometry_database.put("length_divisions", 4);
  geometry_database.put("height", 6);
  geometry_database.put("height_divisions", 5);
  boost::optional<boost::property_tree::ptree const &> units_optional_database;
  adamantine::Geometry<2> geometry(communicator, geometry_database,
                                   units_optional_database);

  // Create the DoFHandler
  dealii::hp::FECollection<2> fe_collection;
  fe_collection.push_back(dealii::FE_Q<2>(2));
  fe_collection.push_back(dealii::FE_Nothing<2>());
  dealii::DoFHandler<2> dof_handler(geometry.get_triangulation());
  dof_handler.distribute_dofs(fe_collection);
  // Create the MaterialProperty
  boost::property_tree::ptree mat_prop_database;
  mat_prop_database.put("property_format", "polynomial");
  mat_prop_database.put("n_materials", 1);
  mat_prop_database.put("material_0.solid.density", 1.);
  mat_prop_database.put("material_0.powder.density", 1.);
  mat_prop_database.put("material_0.liquid.density", 1.);
  mat_prop_database.put("material_0.solid.specific_heat", 1.);
  mat_prop_database.put("material_0.powder.specific_heat", 1.);
  mat_prop_database.put("material_0.liquid.specific_heat", 1.);
  mat_prop_database.put("material_0.solid.thermal_conductivity_x", 10.);
  mat_prop_database.put("material_0.solid.thermal_conductivity_z", 10.);
  mat_prop_database.put("material_0.powder.thermal_conductivity_x", 10.);
  mat_prop_database.put("material_0.powder.thermal_conductivity_z", 10.);
  mat_prop_database.put("material_0.liquid.thermal_conductivity_x", 10.);
  mat_prop_database.put("material_0.liquid.thermal_conductivity_z", 10.);
  adamantine::MaterialProperty<2, 1, 0, adamantine::SolidLiquidPowder,
                               dealii::MemorySpace::Host>
      mat_properties(communicator, geometry.get_triangulation(),
                     mat_prop_database);

  boost::property_tree::ptree output_database;
  std::string const prefix =
      "restart_test_" +
      std::to_string(dealii::Utilities::MPI::n_mpi_processes(communicator));
  std::string const filename = prefix + ".bp";
  output_database.put("filename_prefix", prefix);
  output_database.put("thermal_output", true);
  output_database.put("adios2_visualization_output", true);
  dealii::LA::distributed::Vector<double> temperature;
  temperature.reinit(
      dof_handler.locally_owned_dofs(),
      dealii::DoFTools::extract_locally_relevant_dofs(dof_handler),
      communicator);
  auto write =
      [&](auto &processor, unsigned int step, double time, double value)
  {
    temperature = value;
    processor.template write_thermal_output<Kokkos::LayoutRight>(
        step, time, temperature, mat_properties.get_state(),
        mat_properties.get_dofs_map(), mat_properties.get_dof_handler());
  };
  auto verify = [&](std::vector<double> const &times,
                    std::vector<double> const &temperatures)
  {
    adios2::ADIOS adios(communicator);
    auto io = adios.DeclareIO("verify_restart");
    auto reader = io.Open(filename, adios2::Mode::Read);
    for (unsigned int i = 0; i < times.size(); ++i)
    {
      BOOST_REQUIRE(reader.BeginStep() == adios2::StepStatus::OK);
      double time = -1.;
      reader.Get(io.InquireVariable<double>("step"), time, adios2::Mode::Sync);
      BOOST_CHECK_EQUAL(time, times[i]);
      auto variable = io.InquireVariable<double>("temperature");
      auto blocks = reader.BlocksInfo(variable, reader.CurrentStep());
      for (auto const &block : blocks)
      {
        variable.SetBlockSelection(block.BlockID);
        std::vector<double> values;
        reader.Get(variable, values, adios2::Mode::Sync);
        BOOST_CHECK(!values.empty());
        for (double value : values)
          BOOST_CHECK_EQUAL(value, temperatures[i]);
      }
      reader.EndStep();
    }
    BOOST_CHECK(reader.BeginStep() == adios2::StepStatus::EndOfStream);
    reader.Close();
  };
  auto remove = [&]()
  {
    MPI_Barrier(communicator);
    if (dealii::Utilities::MPI::this_mpi_process(communicator) == 0)
      std::filesystem::remove_all(filename);
    MPI_Barrier(communicator);
  };
  remove();
  // The stored BP index differs deliberately from the simulation step.
  for (double restart_time : {2., 1., 0.5, 0., 3.})
  {
    {
      adamantine::PostProcessor<2> processor(communicator, output_database,
                                             dof_handler);
      for (unsigned int i = 0; i < 3; ++i)
        write(processor, 10 * i, i, 10. + i);
    }
    {
      adamantine::PostProcessor<2> processor(communicator, output_database,
                                             dof_handler);
      processor.restart_from_checkpoint(restart_time);
      write(processor, 30, restart_time, 100.);
      write(processor, 40, restart_time + 1., 101.);
    }
    std::vector<double> times, values;
    for (unsigned int i = 0; i < 3 && i < restart_time; ++i)
    {
      times.push_back(i);
      values.push_back(10. + i);
    }
    times.insert(times.end(), {restart_time, restart_time + 1.});
    values.insert(values.end(), {100., 101.});
    verify(times, values);
    remove();
  }
  // A restart with a new output prefix creates a fresh series.
  {
    adamantine::PostProcessor<2> processor(communicator, output_database,
                                           dof_handler);
    processor.restart_from_checkpoint(5.);
    write(processor, 50, 5., 105.);
  }
  verify({5.}, {105.});
  // A fresh simulation still replaces an existing series.
  {
    adamantine::PostProcessor<2> processor(communicator, output_database,
                                           dof_handler);
    write(processor, 0, 0., 1.);
  }
  verify({0.}, {1.});
  remove();
#endif
}
