/* SPDX-FileCopyrightText: Copyright (c) 2016 - 2026, the adamantine authors.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */

#include <PostProcessor.hh>
#include <instantiation.hh>

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/filtered_iterator.h>
#include <deal.II/numerics/data_component_interpretation.h>

#include <boost/algorithm/string/predicate.hpp>

#ifdef ADAMANTINE_WITH_ADIOS2
#include <boost/property_tree/xml_parser.hpp>

#include <charconv>
#endif

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <type_traits>
#include <unordered_map>

namespace adamantine
{
template <int dim>
PostProcessor<dim>::PostProcessor(MPI_Comm const &communicator,
                                  boost::property_tree::ptree const &database,
                                  dealii::DoFHandler<dim> &dof_handler,
                                  int ensemble_member_index)
    : _communicator(communicator)
{
  // This is internal data we embed in the database that is intended to be set
  // in the application (not by the user in the input file)
  _thermal_output = database.get("thermal_output", false);
  _thermal_quadrature =
      database.get<std::string>("thermal_quadrature", "gauss");
  _mechanical_output = database.get("mechanical_output", false);
  ASSERT(_thermal_output != _mechanical_output, "Internal error");
  if (_thermal_output)
  {
    _thermal_dof_handler = &dof_handler;
  }
  else
  {
    _mechanical_dof_handler = &dof_handler;
  }

  // PropertyTreeInput post_processor.filename_prefix
  _filename_prefix = database.get<std::string>("filename_prefix");
  if (ensemble_member_index >= 0)
  {
    _filename_prefix =
        _filename_prefix + "_m" + std::to_string(ensemble_member_index);
  }

  // PropertyTreeInput post_processor.output_dir
  _output_dir = database.get<std::string>("output_dir", "");

  // PropertyTreeInput post_processor.adios2_raw_output
  _adios2_raw_output = database.get("adios2_raw_output", false);

  // PropertyTreeInput post_processor.adios2_visualization_output
  _adios2_visualization_output =
      database.get("adios2_visualization_output", false);

  // PropertyTreeInput post_processor.additional_output_refinement
  _additional_output_refinement =
      database.get<unsigned int>("additional_output_refinement", 0);
}

template <int dim>
PostProcessor<dim>::PostProcessor(
    MPI_Comm const &communicator, boost::property_tree::ptree const &database,
    dealii::DoFHandler<dim> &thermal_dof_handler,
    dealii::DoFHandler<dim> &mechanical_dof_handler, int ensemble_member_index)
    : _communicator(communicator)
{
  _thermal_output = database.get("thermal_output", false);
  _thermal_quadrature =
      database.get<std::string>("thermal_quadrature", "gauss");
  _mechanical_output = database.get("mechanical_output", false);
  ASSERT(_thermal_output, "Internal error");
  ASSERT(_mechanical_output, "Internal error");
  _thermal_dof_handler = &thermal_dof_handler;
  _mechanical_dof_handler = &mechanical_dof_handler;

  // PropertyTreeInput post_processor.filename_prefix
  _filename_prefix = database.get<std::string>("filename_prefix");
  if (ensemble_member_index >= 0)
  {
    _filename_prefix =
        _filename_prefix + "_m" + std::to_string(ensemble_member_index);
  }

  // PropertyTreeInput post_processor.output_dir
  _output_dir = database.get<std::string>("output_dir", "");

  // PropertyTreeInput post_processor.adios2_raw_output
  _adios2_raw_output = database.get("adios2_raw_output", false);

  // PropertyTreeInput post_processor.adios2_visualization_output
  _adios2_visualization_output =
      database.get("adios2_visualization_output", false);

  // PropertyTreeInput post_processor.additional_output_refinement
  _additional_output_refinement =
      database.get<unsigned int>("additional_output_refinement", 0);
}

template <int dim>
void PostProcessor<dim>::write_pvd() const
{
  if (_adios2_visualization_output)
    return;

  unsigned int rank = dealii::Utilities::MPI::this_mpi_process(_communicator);
  if (rank == 0)
  {
    std::ofstream output(_output_dir + _filename_prefix + ".pvd");
    dealii::DataOutBase::write_pvd_record(output, _times_filenames);
  }
}

template <int dim>
void PostProcessor<dim>::restart_from_checkpoint(double time)
{
  _restart_time = time;
}

template <int dim>
dealii::Vector<double> PostProcessor<dim>::get_von_mises_stress(
    std::vector<std::vector<dealii::SymmetricTensor<2, dim>>> const
        &stress_tensor)
{
  // TODO The stress tensor is computed at the quadrature points. We should
  // interpolate the values at the support points of the displacement. To do
  // that we need to create a FE_Q that uses the quadrature point as support
  // points and then evaluate the new FE at the support points of the
  // displacement. This means using two different DoFHandler. For simplicity, we
  // currently just average the values on the cells.
  dealii::Vector<double> von_mises_stress(
      _mechanical_dof_handler->get_triangulation().n_active_cells());
  // Currently we only support computing the von mises in 3D.
  if constexpr (dim == 3)
  {
    unsigned int const n_quad_pts =
        stress_tensor.size() > 0 ? stress_tensor[0].size() : 0;
    unsigned int cell_id = 0;
    for (auto const &cell : _mechanical_dof_handler->active_cell_iterators())
    {
      if (cell->is_locally_owned() && cell->active_fe_index() == 0)
      {
        double cell_stress = 0.0;
        for (unsigned int q = 0; q < n_quad_pts; ++q)
        {
          auto const &tensor = stress_tensor[cell_id][q];
          cell_stress += std::sqrt(
              0.5 *
              (dealii::Utilities::fixed_power<2>(tensor[0][0] - tensor[1][1]) +
               dealii::Utilities::fixed_power<2>(tensor[1][1] - tensor[2][2]) +
               dealii::Utilities::fixed_power<2>(tensor[2][2] - tensor[0][0]) +
               6.0 * (dealii::Utilities::fixed_power<2>(tensor[0][1]) +
                      dealii::Utilities::fixed_power<2>(tensor[1][2]) +
                      dealii::Utilities::fixed_power<2>(tensor[2][0]))));
        }

        von_mises_stress(cell->active_cell_index()) = cell_stress / n_quad_pts;
      }
      ++cell_id;
    }
  }

  return von_mises_stress;
}

template <int dim>
dealii::Vector<double> PostProcessor<dim>::get_hydrostatic_stress(
    std::vector<std::vector<dealii::SymmetricTensor<2, dim>>> const
        &stress_tensor)
{
  // TODO The stress tensor is computed at the quadrature points. We should
  // interpolate the values at the support points of the displacement. To do
  // that we need to create a FE_Q that uses the quadrature point as support
  // points and then evaluate the new FE at the support points of the
  // displacement. This means using two different DoFHandler. For simplicity, we
  // currently just average the values on the cells.
  dealii::Vector<double> hydrostatic_stress(
      _mechanical_dof_handler->get_triangulation().n_active_cells());
  unsigned int const n_quad_pts =
      stress_tensor.size() > 0 ? stress_tensor[0].size() : 0;

  unsigned int cell_id = 0;
  for (auto const &cell : _mechanical_dof_handler->active_cell_iterators())
  {
    if (cell->is_locally_owned() && cell->active_fe_index() == 0)
    {
      double cell_stress = 0.0;
      for (unsigned int q = 0; q < n_quad_pts; ++q)
      {
        auto const &tensor = stress_tensor[cell_id][q];
        cell_stress += dealii::trace(tensor) / dim;
      }
      hydrostatic_stress(cell->active_cell_index()) = cell_stress / n_quad_pts;
    }
    ++cell_id;
  }
  return hydrostatic_stress;
}

template <int dim>
dealii::Vector<double> PostProcessor<dim>::get_equivalent_plastic_strain(
    std::vector<std::vector<double>> const &equivalent_plastic_strain)
{
  dealii::Vector<double> equivalent_strain(
      _mechanical_dof_handler->get_triangulation().n_active_cells());
  unsigned int const n_quad_pts = equivalent_plastic_strain.size() > 0
                                      ? equivalent_plastic_strain[0].size()
                                      : 0;
  unsigned int cell_id = 0;
  for (auto const &cell : _mechanical_dof_handler->active_cell_iterators())
  {
    if (cell->is_locally_owned() && cell->active_fe_index() == 0)
    {
      double cell_eq_strain = 0.0;
      for (unsigned int q = 0; q < n_quad_pts; ++q)
      {
        cell_eq_strain += equivalent_plastic_strain[cell_id][q];
      }

      equivalent_strain(cell->active_cell_index()) =
          cell_eq_strain / n_quad_pts;
    }
    ++cell_id;
  }
  return equivalent_strain;
}

template <int dim>
void PostProcessor<dim>::thermal_dataout(
    dealii::LA::distributed::Vector<double> const &temperature)
{
  temperature.update_ghost_values();
  _data_out.add_data_vector(*_thermal_dof_handler, temperature, "temperature");
}

template <int dim>
void PostProcessor<dim>::mechanical_dataout(
    dealii::LA::distributed::Vector<double> const &displacement,
    StrainPostProcessor<dim> const &strain,
    std::vector<std::vector<dealii::SymmetricTensor<2, dim>>> const
        &stress_tensor,
    std::vector<std::vector<double>> const &equivalent_plastic_strain)
{
  // Add the displacement to the output
  displacement.update_ghost_values();
  std::vector<std::string> displacement_names(dim, "displacement");
  std::vector<dealii::DataComponentInterpretation::DataComponentInterpretation>
      displacement_data_component_interpretation(
          dim,
          dealii::DataComponentInterpretation::component_is_part_of_vector);
  _data_out.add_data_vector(*_mechanical_dof_handler, displacement,
                            displacement_names,
                            displacement_data_component_interpretation);

  // Add the strain tensor to the output
  _data_out.add_data_vector(*_mechanical_dof_handler, displacement, strain);

  // Add the von Mises stress
  dealii::Vector<double> von_mises_stress = get_von_mises_stress(stress_tensor);
  _data_out.add_data_vector(von_mises_stress, "von_Mises_stress");

  // Add the hydrostatic stress
  dealii::Vector<double> hydrostatic_stress =
      get_hydrostatic_stress(stress_tensor);
  _data_out.add_data_vector(hydrostatic_stress, "hydrostatic_stress");

  // Add equivalent plastic strain
  dealii::Vector<double> equivalent_strain =
      get_equivalent_plastic_strain(equivalent_plastic_strain);
  _data_out.add_data_vector(equivalent_strain, "equivalent_plastic_strain");
}

template <int dim>
void PostProcessor<dim>::subdomain_dataout()
{
  dealii::DoFHandler<dim> *dof_handler =
      (_thermal_dof_handler) ? _thermal_dof_handler : _mechanical_dof_handler;
  unsigned int const n_active_cells =
      dof_handler->get_triangulation().n_active_cells();
  dealii::types::subdomain_id subdomain_id =
      dof_handler->get_triangulation().locally_owned_subdomain();
  dealii::Vector<float> subdomain(n_active_cells);
  for (unsigned int i = 0; i < subdomain.size(); ++i)
    subdomain[i] = subdomain_id;
  _data_out.add_data_vector(subdomain, "subdomain");
}

template <int dim>
void PostProcessor<dim>::write_pvtu(unsigned int time_step, double time)
{
  dealii::DoFHandler<dim> *dof_handler =
      (_thermal_dof_handler) ? _thermal_dof_handler : _mechanical_dof_handler;
  dealii::types::subdomain_id subdomain_id =
      dof_handler->get_triangulation().locally_owned_subdomain();
  _data_out.build_patches(_additional_output_refinement);
  if (_adios2_visualization_output)
  {
    write_adios2_visualization(time_step, time);
    return;
  }
  std::string local_filename = _output_dir + _filename_prefix + "." +
                               dealii::Utilities::to_string(time_step) + "." +
                               dealii::Utilities::to_string(subdomain_id);
  std::ofstream output((local_filename + ".vtu").c_str());
  dealii::DataOutBase::VtkFlags flags(time);
  _data_out.set_flags(flags);
  _data_out.write_vtu(output);

  unsigned int rank = dealii::Utilities::MPI::this_mpi_process(_communicator);
  if (rank == 0)
  {
    std::vector<std::string> filenames;
    unsigned int comm_size =
        dealii::Utilities::MPI::n_mpi_processes(_communicator);
    for (unsigned int i = 0; i < comm_size; ++i)
    {
      std::string local_name = _filename_prefix + "." +
                               dealii::Utilities::to_string(time_step) + "." +
                               dealii::Utilities::to_string(i) + ".vtu";
      filenames.push_back(local_name);
    }
    std::string pvtu_filename = _output_dir + _filename_prefix + "." +
                                dealii::Utilities::to_string(time_step) +
                                ".pvtu";
    std::ofstream pvtu_output(pvtu_filename.c_str());
    _data_out.write_pvtu_record(pvtu_output, filenames);

    // Associate the time to the time step.
    _times_filenames.push_back(
        std::pair<double, std::string>(time, pvtu_filename));
  }
}

template <int dim>
void PostProcessor<dim>::write_adios2_visualization(
    [[maybe_unused]] unsigned int time_step, [[maybe_unused]] double time)
{
#ifdef ADAMANTINE_WITH_ADIOS2
  // Reuse deal.II's VTU serialization to preserve its vertex ordering, tensor
  // padding, and point/cell field associations. The XML is only an in-memory
  // intermediate; BP contains typed arrays, not an opaque VTU payload.
  dealii::DataOutBase::VtkFlags flags(time);
  flags.compression_level = dealii::DataOutBase::CompressionLevel::plain_text;
  _data_out.set_flags(flags);
  std::stringstream xml;
  xml << std::setprecision(std::numeric_limits<double>::max_digits10);
  _data_out.write_vtu(xml);
  _data_out.set_flags(dealii::DataOutBase::VtkFlags(time));
  boost::property_tree::ptree tree;
  boost::property_tree::read_xml(xml, tree);
  auto const &piece = tree.get_child("VTKFile.UnstructuredGrid.Piece");
  auto const n_points = piece.get<std::uint64_t>("<xmlattr>.NumberOfPoints");
  auto const n_cells = piece.get<std::uint64_t>("<xmlattr>.NumberOfCells");

  if (!_visualization_stream)
    _visualization_stream =
        std::make_unique<VisualizationStream>(_communicator);
  auto &io = _visualization_stream->io;
  auto define_variable = [&](auto value, std::string const &name,
                             adios2::Dims const &count = adios2::Dims{})
  {
    using Value = decltype(value);
    auto variable = io.template InquireVariable<Value>(name);
    if (!variable)
      variable = io.template DefineVariable<Value>(name, {}, {}, count);
    else if (variable.ShapeID() == adios2::ShapeID::LocalArray)
      variable.SetSelection({{}, count});
    return variable;
  };
  std::string schema =
      "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\">"
      "<UnstructuredGrid><Piece NumberOfPoints=\"NumberOfPoints\" "
      "NumberOfCells=\"NumberOfCells\"><Points>"
      "<DataArray Name=\"vertices\"/></Points><Cells>"
      "<DataArray Name=\"connectivity\"/><DataArray Name=\"types\"/>"
      "</Cells>";
  // VTX uses legacy connectivity: each row begins with its vertex count.
  std::vector<std::uint64_t> connectivity;
  if (n_cells > 0)
  {
    for (auto const &entry : piece.get_child("Cells"))
      if (entry.first == "DataArray" && entry.second.template get<std::string>(
                                            "<xmlattr>.Name") == "connectivity")
      {
        std::istringstream values(entry.second.data());
        for (std::uint64_t c = 0; c < n_cells; ++c)
        {
          connectivity.push_back(1u << dim);
          for (unsigned int v = 0; v < (1u << dim); ++v)
          {
            std::uint64_t index;
            values >> index;
            connectivity.push_back(index);
          }
        }
      }
  }

  std::string parse_error;
  std::vector<std::pair<adios2::Variable<double>, std::vector<double>>> arrays;
  auto prepare_array = [&](std::string const &name,
                           boost::property_tree::ptree const &array,
                           std::uint64_t count)
  {
    auto const components =
        array.get<unsigned int>("<xmlattr>.NumberOfComponents", 1);
    std::vector<double> data(count * components);
    std::istringstream values(array.data());
    std::string token;
    for (std::size_t i = 0; i < data.size(); ++i)
    {
      if (values >> token)
      {
        auto const *end = token.data() + token.size();
        auto const result = std::from_chars(token.data(), end, data[i]);
        if (result.ec == std::errc{} && result.ptr == end)
          continue;
      }
      parse_error = "Invalid or missing VTX value in " + name + " at index " +
                    std::to_string(i);
      return;
    }
    if (values >> token)
    {
      parse_error = "Too many VTX values in " + name;
      return;
    }
    auto variable = define_variable(double{}, name, {count, components});
    arrays.emplace_back(std::move(variable), std::move(data));
  };
  if (n_points > 0)
    prepare_array("vertices", piece.get_child("Points.DataArray"), n_points);
  for (std::string const association : {"PointData", "CellData"})
  {
    schema += "<" + association + ">";
    if (association == "PointData")
      schema += "<DataArray Name=\"TIME\">step</DataArray>";
    auto const count = association == "PointData" ? n_points : n_cells;
    if (auto entries = piece.get_child_optional(association);
        count > 0 && entries)
      for (auto const &entry : *entries)
        if (entry.first == "DataArray")
        {
          auto const name =
              entry.second.template get<std::string>("<xmlattr>.Name");
          prepare_array(name, entry.second, count);
          schema += "<DataArray Name=\"" + name + "\"/>";
        }
    schema += "</" + association + ">";
  }
  schema += "</Piece></UnstructuredGrid></VTKFile>";
  // Use the field names from a rank that wrote mesh blocks. If the whole
  // mesh is empty, rank zero provides the schema without fields.
  auto const invalid_rank = std::numeric_limits<unsigned int>::max();
  auto const rank = dealii::Utilities::MPI::this_mpi_process(_communicator);
  unsigned int const candidates[] = {n_cells > 0 ? rank : invalid_rank,
                                     parse_error.empty() ? invalid_rank : rank};
  unsigned int selected[2];
  dealii::Utilities::MPI::min(candidates, _communicator, selected);
  auto const [schema_rank, error_rank] = selected;

  // Report malformed arrays on all ranks before opening the collective file.
  if (error_rank != invalid_rank)
    throw std::runtime_error(dealii::Utilities::MPI::broadcast(
        _communicator, parse_error, error_rank));
  io.template DefineAttribute<std::string>(
      "vtk.xml",
      dealii::Utilities::MPI::broadcast(
          _communicator, schema, schema_rank == invalid_rank ? 0 : schema_rank),
      "", "/", true);
  auto &engine = _visualization_stream->engine;
  if (!engine)
  {
    auto const filename = _output_dir + _filename_prefix + ".bp";
    bool exists = false;
    if (rank == 0)
      exists = std::filesystem::exists(filename);
    exists = dealii::Utilities::MPI::broadcast(_communicator, exists, 0);
    auto mode = adios2::Mode::Write;
    if (exists)
    {
      // BP steps count output frames, not simulation timesteps. Inspect the
      // stored times before opening the writer, which can truncate metadata.
      auto read_io = _visualization_stream->adios.DeclareIO("restart_times");
      read_io.SetEngine("BP5");
      auto reader = read_io.Open(filename, adios2::Mode::Read);
      std::size_t keep_steps = 0;
      while (reader.BeginStep() == adios2::StepStatus::OK)
      {
        auto variable = read_io.InquireVariable<double>("step");
        ASSERT_THROW(static_cast<bool>(variable),
                     "Missing time in BP visualization restart");
        double stored_time;
        reader.Get(variable, stored_time, adios2::Mode::Sync);
        reader.EndStep();
        if (stored_time >= _restart_time)
          break;
        ++keep_steps;
      }
      reader.Close();
      io.SetParameter("AppendAfterSteps", std::to_string(keep_steps));
      mode = adios2::Mode::Append;
    }
    engine = io.Open(filename, mode);
  }
  engine.BeginStep();
  auto put_local_count = [&](std::string const &name, auto value)
  {
    auto variable = io.template InquireVariable<decltype(value)>(name);
    if (!variable)
      variable = io.template DefineVariable<decltype(value)>(
          name, {adios2::LocalValueDim});
    engine.Put(variable, value, adios2::Mode::Sync);
  };
  put_local_count("NumberOfPoints", n_points);
  put_local_count("NumberOfCells", n_cells);

  // VTX expects one cell type and one time value for the entire output step.
  auto types = define_variable(unsigned{}, "types");
  auto step = define_variable(double{}, "step");
  if (rank == 0)
  {
    engine.Put(types, static_cast<unsigned int>(dim == 2 ? 9 : 12),
               adios2::Mode::Sync);
    engine.Put(step, time, adios2::Mode::Sync);
  }
  if (n_cells > 0)
  {
    auto variable = define_variable(std::uint64_t{}, "connectivity",
                                    {n_cells, (1u << dim) + 1});
    engine.Put(variable, connectivity.data(), adios2::Mode::Sync);
  }

  for (auto &[variable, data] : arrays)
    engine.Put(variable, data.data(), adios2::Mode::Sync);
  engine.EndStep();
#endif
}

template <int dim>
void PostProcessor<dim>::write_raw_output_impl(
    [[maybe_unused]] unsigned int time_step, [[maybe_unused]] double time,
    [[maybe_unused]] dealii::LA::distributed::Vector<double> const &temperature,
    [[maybe_unused]] dealii::LA::distributed::Vector<double> const
        &displacement,
    [[maybe_unused]] std::vector<
        std::vector<dealii::SymmetricTensor<2, dim>>> const &stress,
    [[maybe_unused]] std::vector<std::vector<double>> const
        &equivalent_plastic_strain,
    [[maybe_unused]] std::vector<double> const &material_state,
    [[maybe_unused]] unsigned int n_states,
    [[maybe_unused]] dealii::DoFHandler<dim> const &material_dof_handler)
{
#ifdef ADAMANTINE_WITH_ADIOS2
  auto const rank = dealii::Utilities::MPI::this_mpi_process(_communicator);
  // Independent files make empty ranks and variable-sized local meshes
  // explicit.
  adios2::ADIOS adios(MPI_COMM_SELF);
  auto io = adios.DeclareIO("raw");
  io.SetEngine("BP5");
  io.DefineAttribute<unsigned int>("schema_version", 1);
  io.DefineAttribute<unsigned int>("dimension", dim);
  io.DefineAttribute<unsigned int>("rank", rank);
  io.DefineAttribute<unsigned int>(
      "mpi_size", dealii::Utilities::MPI::n_mpi_processes(_communicator));
  io.DefineAttribute<std::string>("tensor_order", "row-major full dim x dim");
  auto engine = io.Open(_output_dir + _filename_prefix + "." +
                            dealii::Utilities::to_string(time_step) + "." +
                            dealii::Utilities::to_string(rank) + ".raw.bp",
                        adios2::Mode::Write);
  engine.BeginStep();
  auto scalar = [&](std::string const &name, auto value)
  {
    auto variable = io.DefineVariable<decltype(value)>(name);
    engine.Put(variable, value, adios2::Mode::Sync);
  };
  auto array = [&](std::string const &name, auto const &values)
  {
    using Value = typename std::decay_t<decltype(values)>::value_type;
    if (!values.empty())
    {
      auto variable =
          io.DefineVariable<Value>(name, {values.size()}, {0}, {values.size()});
      engine.Put(variable, values.data(), adios2::Mode::Sync);
    }
  };
  scalar("time", time);
  scalar("time_step", time_step);
  // Every mesh record uses locally owned active cells in iterator order.
  auto mesh = [&](std::string const &name,
                  dealii::DoFHandler<dim> const &handler,
                  dealii::LA::distributed::Vector<double> const &solution)
  {
    bool const has_solution = name != "material";
    if (has_solution)
      solution.update_ghost_values();
    std::vector<double> vertices, coefficients, quadrature_points, jxw;
    std::vector<std::uint64_t> quadrature_offsets{0};
    std::vector<std::uint64_t> dof_indices, offsets{0}, fe_indices,
        material_ids;
    std::string cell_ids;
    for (auto const &cell : handler.active_cell_iterators())
      if (cell->is_locally_owned())
      {
        cell_ids += cell->id().to_string() + "\n";
        fe_indices.push_back(cell->active_fe_index());
        material_ids.push_back(cell->material_id());
        for (unsigned int v = 0;
             v < dealii::GeometryInfo<dim>::vertices_per_cell; ++v)
          for (unsigned int d = 0; d < dim; ++d)
            vertices.push_back(cell->vertex(v)[d]);
        std::vector<dealii::types::global_dof_index> indices(
            cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(indices);
        for (auto index : indices)
        {
          dof_indices.push_back(index);
          if (has_solution)
            coefficients.push_back(solution[index]);
        }
        offsets.push_back(dof_indices.size());
        if (has_solution && cell->get_fe().n_dofs_per_cell() > 0)
        {
          unsigned int const order = cell->get_fe().degree + 1;
          dealii::Quadrature<dim> quadrature = dealii::QGauss<dim>(order);
          if (name == "thermal" &&
              boost::iequals(_thermal_quadrature, "lobatto"))
            quadrature = dealii::QGaussLobatto<dim>(order);
          dealii::FEValues<dim> values(cell->get_fe(), quadrature,
                                       dealii::update_quadrature_points |
                                           dealii::update_JxW_values);
          values.reinit(cell);
          for (unsigned int q = 0; q < quadrature.size(); ++q)
          {
            for (unsigned int d = 0; d < dim; ++d)
              quadrature_points.push_back(values.quadrature_point(q)[d]);
            jxw.push_back(values.JxW(q));
          }
        }
        quadrature_offsets.push_back(jxw.size());
      }
    scalar(name + "/n_cells", static_cast<std::uint64_t>(fe_indices.size()));
    scalar(name + "/n_global_dofs",
           static_cast<std::uint64_t>(handler.n_dofs()));
    io.DefineAttribute<std::string>(name + "/cell_ids", cell_ids);
    for (unsigned int i = 0; i < handler.get_fe_collection().size(); ++i)
      io.DefineAttribute<std::string>(
          name + "/fe_" + std::to_string(i),
          handler.get_fe_collection()[i].get_name());
    array(name + "/vertices", vertices);
    array(name + "/active_fe_indices", fe_indices);
    array(name + "/material_ids", material_ids);
    array(name + "/dof_offsets", offsets);
    array(name + "/dof_indices", dof_indices);
    if (has_solution)
    {
      array(name + "/coefficients", coefficients);
      array(name + "/quadrature_points", quadrature_points);
      array(name + "/quadrature_JxW", jxw);
      array(name + "/quadrature_offsets", quadrature_offsets);
      io.DefineAttribute<std::string>(
          name + "/quadrature_type",
          name == "thermal" && boost::iequals(_thermal_quadrature, "lobatto")
              ? "lobatto"
              : "gauss");
    }
  };
  mesh("material", material_dof_handler, {});
  scalar("material/n_states", n_states);
  array("material/state", material_state);
  if (_thermal_output)
    mesh("thermal", *_thermal_dof_handler, temperature);
  if (_mechanical_output)
  {
    mesh("mechanical", *_mechanical_dof_handler, displacement);
    std::vector<double> stress_values, equivalent_values;
    std::vector<std::uint64_t> stress_offsets{0}, equivalent_offsets{0};
    unsigned int local_index = 0;
    for (auto const &cell : _mechanical_dof_handler->active_cell_iterators())
    {
      if (cell->is_locally_owned())
      {
        for (auto const &tensor : stress.at(local_index))
          for (unsigned int i = 0; i < dim; ++i)
            for (unsigned int j = 0; j < dim; ++j)
              stress_values.push_back(tensor[i][j]);
        stress_offsets.push_back(stress_values.size() / (dim * dim));
        for (double value : equivalent_plastic_strain.at(local_index))
          equivalent_values.push_back(value);
        equivalent_offsets.push_back(equivalent_values.size());
      }
      ++local_index;
    }
    array("mechanical/stress", stress_values);
    array("mechanical/stress_offsets", stress_offsets);
    array("mechanical/equivalent_plastic_strain", equivalent_values);
    array("mechanical/equivalent_plastic_strain_offsets", equivalent_offsets);
  }
  engine.EndStep();
  engine.Close();
#endif
}
} // namespace adamantine

INSTANTIATE_DIM(PostProcessor)
