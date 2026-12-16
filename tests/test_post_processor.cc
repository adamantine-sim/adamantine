/* SPDX-FileCopyrightText: Copyright (c) 2016 - 2026, the adamantine authors.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */

#include "MaterialStates.hh"

#include <deal.II/base/symmetric_tensor.h>
#define BOOST_TEST_MODULE PostProcessor

#include <Geometry.hh>
#include <GoldakHeatSource.hh>
#include <MaterialProperty.hh>
#include <MechanicalOperator.hh>
#include <PostProcessor.hh>
#include <ThermalOperator.hh>

#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/numerics/vector_tools.h>

#include <filesystem>
#ifdef ADAMANTINE_WITH_ADIOS2
#include <adios2.h>
#endif

#include "main.cc"

#ifdef ADAMANTINE_WITH_ADIOS2
namespace
{
void check_raw_output(bool enabled, bool mechanical)
{
  for (unsigned int step = 0; step < 3; ++step)
  {
    std::string const filename = "test." + std::to_string(step) + ".0.raw.bp";
    BOOST_REQUIRE_EQUAL(std::filesystem::exists(filename), enabled);
    if (!enabled)
      continue;
    adios2::ADIOS adios;
    auto io = adios.DeclareIO("verify_raw");
    auto reader = io.Open(filename, adios2::Mode::Read);
    BOOST_REQUIRE(reader.BeginStep() == adios2::StepStatus::OK);
    auto read = [&](std::string const &name)
    {
      auto variable = io.InquireVariable<double>(name);
      BOOST_REQUIRE(variable);
      std::vector<double> values;
      reader.Get(variable, values, adios2::Mode::Sync);
      return values;
    };
    BOOST_CHECK_EQUAL(read("time")[0], 0.1 * step);
    auto const prefix = mechanical ? "mechanical" : "thermal";
    auto weights = read(std::string(prefix) + "/quadrature_JxW");
    auto points = read(std::string(prefix) + "/quadrature_points");
    BOOST_CHECK_EQUAL(points.size(), weights.size() * (mechanical ? 3 : 2));
    double volume = 0.;
    for (double weight : weights)
      volume += weight;
    BOOST_CHECK_CLOSE(volume, mechanical ? 216. : 72., 1.e-10);
    auto material = read("material/state");
    BOOST_REQUIRE(!material.empty());
    for (std::size_t i = 0; i < material.size(); i += 3)
    {
      BOOST_CHECK_EQUAL(material[i], 1.);
      BOOST_CHECK_EQUAL(material[i + 1], 0.);
      BOOST_CHECK_EQUAL(material[i + 2], 0.);
    }
    if (mechanical)
    {
      auto values = read("mechanical/equivalent_plastic_strain");
      BOOST_REQUIRE(!values.empty());
      for (std::size_t i = 0; i < values.size(); ++i)
        BOOST_CHECK_EQUAL(values[i],
                          1. + std::ldexp(static_cast<double>(i % 27), -40));
      BOOST_CHECK_EQUAL(weights.size(), values.size());
      auto stress = read("mechanical/stress");
      BOOST_CHECK_EQUAL(stress.size(), values.size() * 9);
      for (std::size_t i = 0; i < stress.size(); ++i)
        BOOST_CHECK_EQUAL(stress[i], (i % 9) % 4 == 0 ? 3. : 1.);
      BOOST_CHECK(!read("mechanical/coefficients").empty());
    }
    else
      for (double value : read("thermal/coefficients"))
        BOOST_CHECK_EQUAL(value, 1. + std::ldexp(1., -40));
    BOOST_CHECK(!read("material/vertices").empty());
    BOOST_REQUIRE(io.InquireAttribute<std::string>("material/cell_ids"));
    reader.EndStep();
    reader.Close();
    std::filesystem::remove_all(filename);
  }
}
} // namespace
#endif

BOOST_AUTO_TEST_CASE(thermal_post_processor)
{
#ifdef ADAMANTINE_WITH_ADIOS2
  std::vector<bool> const output_modes = {false, true};
#else
  std::vector<bool> const output_modes = {false};
#endif
  for (bool adios_output : output_modes)
    for (bool raw_output : output_modes)
    {
      MPI_Comm communicator = MPI_COMM_WORLD;

      // Create the Geometry
      boost::property_tree::ptree geometry_database;
      geometry_database.put("import_mesh", false);
      geometry_database.put("length", 12);
      geometry_database.put("length_divisions", 4);
      geometry_database.put("height", 6);
      geometry_database.put("height_divisions", 5);
      boost::optional<boost::property_tree::ptree const &>
          units_optional_database;
      adamantine::Geometry<2> geometry(communicator, geometry_database,
                                       units_optional_database);

      // Create the Boundary
      boost::property_tree::ptree boundary_database;
      boundary_database.put("type", "adiabatic");
      adamantine::Boundary boundary(
          boundary_database, geometry.get_triangulation().get_boundary_ids());

      // Create the DoFHandler
      dealii::hp::FECollection<2> fe_collection;
      fe_collection.push_back(dealii::FE_Q<2>(2));
      fe_collection.push_back(dealii::FE_Nothing<2>());
      dealii::DoFHandler<2> dof_handler(geometry.get_triangulation());
      dof_handler.distribute_dofs(fe_collection);
      dealii::AffineConstraints<double> affine_constraints;
      affine_constraints.close();
      dealii::hp::QCollection<1> q_collection;
      q_collection.push_back(dealii::QGauss<1>(3));
      q_collection.push_back(dealii::QGauss<1>(1));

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

      boost::property_tree::ptree beam_database;
      beam_database.put("depth", 0.1);
      beam_database.put("absorption_efficiency", 0.1);
      beam_database.put("diameter", 1.0);
      beam_database.put("max_power", 10.);
      beam_database.put("scan_path_file", "scan_path.txt");
      beam_database.put("scan_path_file_format", "segment");
      std::vector<std::shared_ptr<adamantine::HeatSource<2>>> heat_sources;
      heat_sources.resize(1);
      heat_sources[0] = std::make_shared<adamantine::GoldakHeatSource<2>>(
          beam_database, units_optional_database);

      // Initialize the ThermalOperator
      adamantine::ThermalOperator<2, 1, false, 0, 2,
                                  adamantine::SolidLiquidPowder,
                                  dealii::MemorySpace::Host>
          thermal_operator(communicator, boundary, mat_properties,
                           heat_sources);
      std::vector<double> deposition_cos(
          geometry.get_triangulation().n_locally_owned_active_cells(), 1.);
      std::vector<double> deposition_sin(
          geometry.get_triangulation().n_locally_owned_active_cells(), 0.);
      thermal_operator.reinit(dof_handler, affine_constraints, q_collection);
      thermal_operator.set_material_deposition_orientation(deposition_cos,
                                                           deposition_sin);
      thermal_operator.compute_inverse_mass_matrix(dof_handler,
                                                   affine_constraints);

      // Create the PostProcessor
      boost::property_tree::ptree post_processor_database;
      post_processor_database.put("filename_prefix", "test");
      post_processor_database.put("thermal_output", true);
      post_processor_database.put("adios2_visualization_output", adios_output);
      post_processor_database.put("adios2_raw_output", raw_output);
      {
        adamantine::PostProcessor<2> post_processor(
            communicator, post_processor_database, dof_handler);
        dealii::LA::distributed::Vector<double, dealii::MemorySpace::Host> src;
        dealii::MatrixFree<2, double> const &matrix_free =
            thermal_operator.get_matrix_free();
        matrix_free.initialize_dof_vector(src);
        for (unsigned int i = 0; i < src.size(); ++i)
          src[i] = 1. + std::ldexp(1., -40);

        for (unsigned int step = 0; step < 3; ++step)
        {
          // Exercise changing local mesh sizes within one visualization series.
          // Keep raw-output fixtures unchanged.
          if (adios_output && !raw_output)
          {
            if (step == 1)
              geometry.get_triangulation().refine_global(1);
            else if (step == 2)
            {
              for (auto const &cell :
                   geometry.get_triangulation().active_cell_iterators())
                if (cell->is_locally_owned())
                  cell->set_coarsen_flag();
              geometry.get_triangulation().execute_coarsening_and_refinement();
            }
            mat_properties.reinit_dofs();
            auto state = mat_properties.get_state();
            Kokkos::deep_copy(state, 0.);
            for (unsigned int cell = 0; cell < state.extent(1); ++cell)
              state(0, cell) = 1.;
            dof_handler.distribute_dofs(fe_collection);
            src.reinit(dof_handler.locally_owned_dofs(), communicator);
            src = 1. + step;
          }
          post_processor.write_thermal_output<Kokkos::LayoutRight>(
              step, 0.1 * step, src, mat_properties.get_state(),
              mat_properties.get_dofs_map(), mat_properties.get_dof_handler());
        }
        post_processor.write_pvd();
      }
#ifdef ADAMANTINE_WITH_ADIOS2
      check_raw_output(raw_output, false);
#endif

      // Check that the files exist
      BOOST_CHECK(std::filesystem::exists("test.pvd") == !adios_output);
      BOOST_CHECK(std::filesystem::exists("test.0.pvtu") == !adios_output);
      BOOST_CHECK(std::filesystem::exists("test.1.pvtu") == !adios_output);
      BOOST_CHECK(std::filesystem::exists("test.2.pvtu") == !adios_output);
      BOOST_CHECK(std::filesystem::exists("test.0.0.vtu") == !adios_output);
      BOOST_CHECK(std::filesystem::exists("test.1.0.vtu") == !adios_output);
      BOOST_CHECK(std::filesystem::exists("test.2.0.vtu") == !adios_output);

#ifdef ADAMANTINE_WITH_ADIOS2
      BOOST_CHECK(std::filesystem::exists("test.bp") == adios_output);
      if (adios_output)
      {
        adios2::ADIOS adios;
        auto io = adios.DeclareIO("verify");
        auto reader = io.Open("test.bp", adios2::Mode::Read);
        std::size_t initial_cells = 0;
        for (unsigned int step = 0; step < 3; ++step)
        {
          BOOST_REQUIRE(reader.BeginStep() == adios2::StepStatus::OK);
          auto schema = io.InquireAttribute<std::string>("vtk.xml");
          BOOST_REQUIRE(schema);
          BOOST_CHECK(schema.Data()[0].find("connectivity") !=
                      std::string::npos);
          auto points = io.InquireVariable<double>("vertices");
          BOOST_REQUIRE(points);
          BOOST_CHECK_EQUAL(points.Count()[1], 3);
          auto connectivity = io.InquireVariable<std::uint64_t>("connectivity");
          BOOST_REQUIRE(connectivity);
          auto solid = io.InquireVariable<double>("solid");
          BOOST_REQUIRE(solid);
          std::vector<double> values;
          reader.Get(solid, values, adios2::Mode::Sync);
          for (auto value : values)
            BOOST_CHECK_EQUAL(value, 1.);
          if (step == 0)
            initial_cells = values.size();
          BOOST_CHECK_EQUAL(values.size(), !raw_output && step == 1
                                               ? initial_cells * 4
                                               : initial_cells);
          if (!raw_output)
          {
            auto temperature = io.InquireVariable<double>("temperature");
            BOOST_REQUIRE(temperature);
            reader.Get(temperature, values, adios2::Mode::Sync);
            for (auto value : values)
              BOOST_CHECK_CLOSE(value, 1. + step, 1.e-10);
          }
          auto time = io.InquireVariable<double>("step");
          double output_time = -1.;
          reader.Get(time, output_time, adios2::Mode::Sync);
          BOOST_CHECK_CLOSE(output_time + 1., 1. + 0.1 * step, 1.e-10);
          reader.EndStep();
        }
        BOOST_CHECK(reader.BeginStep() == adios2::StepStatus::EndOfStream);
        reader.Close();
        std::filesystem::remove_all("test.bp");
      }
#endif

      // Delete the files
      std::remove("test.pvd");
      std::remove("test.0.pvtu");
      std::remove("test.1.pvtu");
      std::remove("test.2.pvtu");
      std::remove("test.0.0.vtu");
      std::remove("test.1.0.vtu");
      std::remove("test.2.0.vtu");

      for (unsigned int step = 0; step < 3; ++step)
        BOOST_CHECK(
            !std::filesystem::exists("test." + std::to_string(step) + ".bp"));
    }
}

BOOST_AUTO_TEST_CASE(mechanical_post_processor)
{
#ifdef ADAMANTINE_WITH_ADIOS2
  std::vector<bool> const output_modes = {false, true};
#else
  std::vector<bool> const output_modes = {false};
#endif
  for (bool adios_output : output_modes)
    for (bool raw_output : output_modes)
    {
      MPI_Comm communicator = MPI_COMM_WORLD;
      int constexpr dim = 3;

      // Create the Geometry
      boost::property_tree::ptree geometry_database;
      geometry_database.put("import_mesh", false);
      geometry_database.put("length", 6);
      geometry_database.put("length_divisions", 3);
      geometry_database.put("height", 6);
      geometry_database.put("height_divisions", 3);
      geometry_database.put("width", 6);
      geometry_database.put("width_divisions", 3);
      boost::optional<boost::property_tree::ptree const &>
          units_optional_database;
      adamantine::Geometry<dim> geometry(communicator, geometry_database,
                                         units_optional_database);
      // Create the DoFHandler
      dealii::hp::FECollection<dim> fe_collection;
      fe_collection.push_back(
          dealii::FESystem<dim>(dealii::FE_Q<dim>(2) ^ dim));
      fe_collection.push_back(
          dealii::FESystem<dim>(dealii::FE_Nothing<dim>() ^ dim));
      dealii::DoFHandler<dim> dof_handler(geometry.get_triangulation());
      dof_handler.distribute_dofs(fe_collection);
      dealii::AffineConstraints<double> affine_constraints;
      dealii::DoFTools::make_hanging_node_constraints(dof_handler,
                                                      affine_constraints);
      dealii::VectorTools::interpolate_boundary_values(
          dof_handler, 0, dealii::Functions::ZeroFunction<dim>(dim),
          affine_constraints);
      affine_constraints.close();
      dealii::hp::QCollection<dim> q_collection;
      q_collection.push_back(dealii::QGauss<dim>(3));
      q_collection.push_back(dealii::QGauss<dim>(1));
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
      mat_prop_database.put("material_0.solid.lame_first_parameter", 2.);
      mat_prop_database.put("material_0.solid.lame_second_parameter", 3.);
      adamantine::MaterialProperty<dim, 1, 0, adamantine::SolidLiquidPowder,
                                   dealii::MemorySpace::Host>
          mat_properties(communicator, geometry.get_triangulation(),
                         mat_prop_database);

      adamantine::MechanicalOperator<dim, 1, 0, adamantine::SolidLiquidPowder,
                                     dealii::MemorySpace::Host>
          mechanical_operator(communicator, mat_properties);
      mechanical_operator.reinit(dof_handler, affine_constraints, q_collection);

      // Create the PostProcessor
      boost::property_tree::ptree post_processor_database;
      post_processor_database.put("filename_prefix", "test");
      post_processor_database.put("mechanical_output", true);
      post_processor_database.put("adios2_visualization_output", adios_output);
      post_processor_database.put("adios2_raw_output", raw_output);
      {
        adamantine::PostProcessor<dim> post_processor(
            communicator, post_processor_database, dof_handler);
        dealii::LA::distributed::Vector<double, dealii::MemorySpace::Host>
            displacement(dof_handler.n_dofs());
        for (unsigned int i = 0; i < displacement.size(); ++i)
          displacement[i] = i % (dim + 1);

        unsigned int const n_cells =
            geometry.get_triangulation().n_active_cells();
        unsigned int const n_q_points = q_collection.max_n_quadrature_points();
        std::vector<std::vector<double>> equivalent_plastic_strain(
            n_cells, std::vector<double>(n_q_points));
        std::vector<std::vector<dealii::SymmetricTensor<2, dim>>> stress(
            n_cells, std::vector<dealii::SymmetricTensor<2, dim>>(n_q_points));
        for (unsigned int c = 0; c < n_cells; ++c)
        {
          for (unsigned int q = 0; q < n_q_points; ++q)
          {
            equivalent_plastic_strain[c][q] =
                1. + std::ldexp(static_cast<double>(q), -40);
            for (unsigned int i = 0; i < dim; ++i)
            {
              for (unsigned int j = 0; j < dim; ++j)
              {
                stress[c][q][i][j] = i == j ? 3. : 1.;
              }
            }
          }
        }

        post_processor.template write_mechanical_output<Kokkos::LayoutRight>(
            0, 0., displacement, stress, equivalent_plastic_strain,
            mat_properties.get_state(), mat_properties.get_dofs_map(),
            mat_properties.get_dof_handler());
        post_processor.template write_mechanical_output<Kokkos::LayoutRight>(
            1, 0.1, displacement, stress, equivalent_plastic_strain,
            mat_properties.get_state(), mat_properties.get_dofs_map(),
            mat_properties.get_dof_handler());
        post_processor.template write_mechanical_output<Kokkos::LayoutRight>(
            2, 0.2, displacement, stress, equivalent_plastic_strain,
            mat_properties.get_state(), mat_properties.get_dofs_map(),
            mat_properties.get_dof_handler());
        post_processor.write_pvd();
      }
#ifdef ADAMANTINE_WITH_ADIOS2
      check_raw_output(raw_output, true);
#endif

      // Check that the files exist
      BOOST_TEST(std::filesystem::exists("test.pvd") == !adios_output);
      BOOST_TEST(std::filesystem::exists("test.0.pvtu") == !adios_output);
      BOOST_TEST(std::filesystem::exists("test.1.pvtu") == !adios_output);
      BOOST_TEST(std::filesystem::exists("test.2.pvtu") == !adios_output);
      BOOST_TEST(std::filesystem::exists("test.0.0.vtu") == !adios_output);
      BOOST_TEST(std::filesystem::exists("test.1.0.vtu") == !adios_output);
      BOOST_TEST(std::filesystem::exists("test.2.0.vtu") == !adios_output);

#ifdef ADAMANTINE_WITH_ADIOS2
      BOOST_CHECK(std::filesystem::exists("test.bp") == adios_output);
      if (adios_output)
      {
        adios2::ADIOS adios;
        auto io = adios.DeclareIO("verify");
        auto reader = io.Open("test.bp", adios2::Mode::Read);
        for (unsigned int step = 0; step < 3; ++step)
        {
          BOOST_REQUIRE(reader.BeginStep() == adios2::StepStatus::OK);
          auto schema = io.InquireAttribute<std::string>("vtk.xml");
          BOOST_REQUIRE(schema);
          BOOST_CHECK(schema.Data()[0].find("connectivity") !=
                      std::string::npos);
          auto points = io.InquireVariable<double>("vertices");
          BOOST_REQUIRE(points);
          BOOST_CHECK_EQUAL(points.Count()[1], 3);
          auto connectivity = io.InquireVariable<std::uint64_t>("connectivity");
          BOOST_REQUIRE(connectivity);
          auto solid = io.InquireVariable<double>("solid");
          BOOST_REQUIRE(solid);
          std::vector<double> values;
          reader.Get(solid, values, adios2::Mode::Sync);
          for (auto value : values)
            BOOST_CHECK_EQUAL(value, 1.);
          auto time = io.InquireVariable<double>("step");
          double output_time = -1.;
          reader.Get(time, output_time, adios2::Mode::Sync);
          BOOST_CHECK_CLOSE(output_time + 1., 1. + 0.1 * step, 1.e-10);
          reader.EndStep();
        }
        BOOST_CHECK(reader.BeginStep() == adios2::StepStatus::EndOfStream);
        reader.Close();
        std::filesystem::remove_all("test.bp");
      }
#endif

      // Delete the files
      std::remove("test.pvd");
      std::remove("test.0.pvtu");
      std::remove("test.1.pvtu");
      std::remove("test.2.pvtu");
      std::remove("test.0.0.vtu");
      std::remove("test.1.0.vtu");
      std::remove("test.2.0.vtu");

      for (unsigned int step = 0; step < 3; ++step)
        BOOST_CHECK(
            !std::filesystem::exists("test." + std::to_string(step) + ".bp"));
    }
}
