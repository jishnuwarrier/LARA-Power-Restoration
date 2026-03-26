"""
Interactive Plotly-based network visualization for DSR simulation.
Opens in browser and uses FULL SCREEN properly.
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import webbrowser
import tempfile
import os


class PlotlyVisualizer:
    """
    Plotly-based visualization that actually uses full screen.
    Opens in browser for better viewing experience.
    """

    def __init__(self, env, auto_open=True):
        """
        Initialize Plotly visualizer.

        Args:
            env: DSREnvironment instance
            auto_open: If True, automatically open in browser
        """
        self.env = env
        self.auto_open = auto_open

        # Build network layout
        self._build_network_layout()

        # Track if we've opened browser
        self.browser_opened = False

    def _build_network_layout(self):
        """Build network graph and compute node positions."""
        nodes = set(self.env.power_graph.nodes()) | set(self.env.road_graph.nodes())

        # Use actual IEEE bus system layouts
        self.pos = self._get_ieee_layout(nodes)

        if self.pos is None:
            # Fallback layout
            self.pos = {node: (i, 0) for i, node in enumerate(sorted(nodes))}

    def _get_ieee_layout(self, nodes):
        """Get predefined layout for standard IEEE test systems."""
        if 'N13' in nodes and 'N14' not in nodes:
            return self._ieee13_layout()
        elif 'N33' in nodes:
            return self._ieee33_layout()
        else:
            return None

    def _ieee13_layout(self):
        """IEEE 13-bus layout - SCALED UP."""
        spacing = 6
        base_y = 15

        return {
            'N1': (0, base_y),
            'N2': (1*spacing, base_y),
            'N3': (2*spacing, base_y),
            'N4': (3*spacing, base_y),
            'N5': (4*spacing, base_y),
            'N6': (5*spacing, base_y),
            'N7': (6*spacing, base_y),
            'N8': (3*spacing, base_y - 6),
            'N9': (4*spacing, base_y - 6),
            'N10': (5*spacing, base_y - 6),
            'N11': (3*spacing, base_y - 12),
            'N12': (4*spacing, base_y - 12),
            'N13': (5*spacing, base_y - 12),
        }

    def _ieee33_layout(self):
        """IEEE 33-bus layout - 4 parallel horizontal rows matching diagram."""
        spacing_h = 6
        spacing_v = 8

        # Main feeder (N0-N18) - Row 2 (middle-upper)
        base_y = 15

        layout = {
            # Row 2: Main feeder N0-N18 (left to right) - all on same straight line
            'N0': (0, base_y),
            'N1': (1*spacing_h, base_y),
            'N2': (2*spacing_h, base_y),
            'N3': (3*spacing_h, base_y),
            'N4': (4*spacing_h, base_y),
            'N5': (5*spacing_h, base_y),
            'N6': (6*spacing_h, base_y),
            'N7': (7*spacing_h, base_y),
            'N8': (8*spacing_h, base_y),
            'N9': (9*spacing_h, base_y),
            'N10': (10*spacing_h, base_y),
            'N11': (11*spacing_h, base_y),
            'N12': (12*spacing_h, base_y),
            'N13': (13*spacing_h, base_y),
            'N14': (14*spacing_h, base_y),
            'N15': (15*spacing_h, base_y),
            'N16': (16*spacing_h, base_y),
            'N17': (17*spacing_h, base_y),
            'N18': (18*spacing_h, base_y),
        }

        # Row 1: N19-N22 (top row, above main feeder)
        top_y = base_y + spacing_v
        layout.update({
            'N19': (1*spacing_h, top_y),   # Above N1
            'N20': (3*spacing_h, top_y),   # Above N3
            'N21': (5*spacing_h, top_y),   # Above N5
            'N22': (7*spacing_h, top_y),   # Above N7
        })

        # Row 3: N26-N33 (below main feeder)
        lower_y = base_y - spacing_v
        layout.update({
            'N26': (4*spacing_h, lower_y),   # Below N4
            'N27': (5*spacing_h, lower_y),   # Below N5
            'N28': (8*spacing_h, lower_y),   # Below N8
            'N29': (9*spacing_h, lower_y),   # Below N9
            'N30': (10*spacing_h, lower_y),  # Below N10
            'N31': (11*spacing_h, lower_y),  # Below N11
            'N32': (12*spacing_h, lower_y),  # Below N12
            'N33': (13*spacing_h, lower_y),  # Below N13
        })

        # Row 4: N23-N25 (bottom row)
        bottom_y = base_y - 2*spacing_v
        layout.update({
            'N23': (3*spacing_h, bottom_y),  # Below N3
            'N24': (4*spacing_h, bottom_y),  # Below N4
            'N25': (8*spacing_h, bottom_y),  # Below N8
        })

        return layout

    def update(self, timestep=None):
        """
        Create/update visualization for current timestep.

        Args:
            timestep: Timestep number (defaults to env.timestep)
        """
        if timestep is None:
            timestep = self.env.timestep

        # Create figure
        fig = go.Figure()

        # Get current state
        energized_nodes = self.env._get_energized_nodes()

        # Draw edges
        self._draw_edges(fig, energized_nodes)

        # Draw nodes
        self._draw_nodes(fig, energized_nodes)

        # Draw switches
        self._draw_switches(fig)

        # Draw faults
        self._draw_faults(fig)

        # Draw agents
        self._draw_agents(fig)

        # Get statistics
        total_faults = len(self.env.scenario.damage_points)
        repaired_faults = sum(1 for work in self.env.damage_work_left.values() if work <= 0)
        total_loads = len(self.env.scenario.loads)
        energized_loads = len([node for node in energized_nodes
                              if node in self.env.scenario.loads])

        # Configure layout
        fig.update_layout(
            title=dict(
                text=f"DSR Network State - Timestep {timestep} | Reward: {self.env.cumulative_reward:.1f}<br>"
                     f"<sub>Faults: {repaired_faults}/{total_faults} | Loads: {energized_loads}/{total_loads} | "
                     f"Roads Closed: {len(self.env.closed_roads)}</sub>",
                x=0.5,
                xanchor='center',
                font=dict(size=20)
            ),
            showlegend=True,
            hovermode='closest',
            plot_bgcolor='white',
            width=None,  # Auto-size to browser window
            height=None,  # Auto-size to browser window
            xaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                scaleanchor="y",
                scaleratio=1,
            ),
            yaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False,
            ),
            margin=dict(l=20, r=20, t=80, b=20),
        )

        # Open in browser
        if self.auto_open:
            # Create temp HTML file
            temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False)
            fig.write_html(temp_file.name, auto_open=True, config={
                'displayModeBar': True,
                'displaylogo': False,
                'modeBarButtonsToRemove': ['lasso2d', 'select2d'],
            })
            temp_file.close()

            if not self.browser_opened:
                print(f"📊 Visualization opened in browser: {temp_file.name}")
                print("💡 Press F11 in browser for true fullscreen!")
                self.browser_opened = True

        return fig

    def _draw_edges(self, fig, energized_nodes):
        """Draw power and road edges with distance information."""
        # Power edges - draw each edge individually to add hover info
        for u, v in self.env.power_graph.edges():
            if u in self.pos and v in self.pos:
                x0, y0 = self.pos[u]
                x1, y1 = self.pos[v]

                # Get edge distance
                edge_data = self.env.power_graph.get_edge_data(u, v)
                distance = edge_data.get('distance', 0) if edge_data else 0

                is_energized = u in energized_nodes and v in energized_nodes

                if is_energized:
                    color = 'green'
                    status = 'Energized'
                    legend_name = 'Power Line (Energized)'
                else:
                    color = 'red'
                    status = 'De-energized'
                    legend_name = 'Power Line (De-energized)'

                hover_text = f"<b>{u} ↔ {v}</b><br>Distance: {distance:.1f} units<br>Status: {status}"

                # Check if this is the N9-N15 tie line (draw with offset)
                is_tie_line = (u == 'N9' and v == 'N15') or (u == 'N15' and v == 'N9')

                if is_tie_line:
                    # Draw N9-N15 tie line above the main feeder with vertical connectors
                    tie_offset = 3.0  # Offset above the main line

                    # Draw vertical connector from N9 up to tie line
                    fig.add_trace(go.Scatter(
                        x=[x0, x0],
                        y=[y0, y0 + tie_offset],
                        mode='lines',
                        line=dict(width=3, color=color),
                        hoverinfo='skip',
                        showlegend=False,
                        legendgroup=legend_name,
                    ))

                    # Draw horizontal tie line at offset
                    fig.add_trace(go.Scatter(
                        x=[x0, x1],
                        y=[y0 + tie_offset, y1 + tie_offset],
                        mode='lines',
                        line=dict(width=3, color=color),
                        hoverinfo='skip',
                        showlegend=False,
                        legendgroup=legend_name,
                    ))

                    # Draw vertical connector from tie line down to N15
                    fig.add_trace(go.Scatter(
                        x=[x1, x1],
                        y=[y1 + tie_offset, y1],
                        mode='lines',
                        line=dict(width=3, color=color),
                        hoverinfo='skip',
                        showlegend=False,
                        legendgroup=legend_name,
                    ))

                    # Midpoint for hover (on the horizontal offset line)
                    mx, my = (x0 + x1) / 2, (y0 + y1) / 2 + tie_offset
                else:
                    # Regular edge drawing
                    # Midpoint for hover
                    mx, my = (x0 + x1) / 2, (y0 + y1) / 2

                    # Draw edge line
                    fig.add_trace(go.Scatter(
                        x=[x0, x1],
                        y=[y0, y1],
                        mode='lines',
                        line=dict(width=3, color=color),
                        hoverinfo='skip',
                        showlegend=False,
                        legendgroup=legend_name,
                    ))

                # Add invisible midpoint for hover
                fig.add_trace(go.Scatter(
                    x=[mx],
                    y=[my],
                    mode='markers',
                    marker=dict(size=10, color=color, opacity=0),
                    hovertext=hover_text,
                    hoverinfo='text',
                    showlegend=False,
                    legendgroup=legend_name,
                ))

        # Add legend entries for power lines
        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode='lines',
            line=dict(width=3, color='green'),
            name='Power Line (Energized)',
            showlegend=True,
        ))

        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode='lines',
            line=dict(width=3, color='red'),
            name='Power Line (De-energized)',
            showlegend=True,
        ))

        # Road edges - draw each road individually with hover info
        for u, v in self.env.road_graph.edges():
            if u in self.pos and v in self.pos:
                x0, y0 = self.pos[u]
                x1, y1 = self.pos[v]

                # Get edge distance
                edge_data = self.env.road_graph.get_edge_data(u, v)
                distance = edge_data.get('distance', 0) if edge_data else 0

                # Midpoint for hover
                mx, my = (x0 + x1) / 2, (y0 + y1) / 2

                edge_tuple = tuple(sorted([u, v]))
                is_closed = edge_tuple in self.env.closed_roads

                if is_closed:
                    color = 'red'
                    status = 'Closed'
                    legend_name = 'Road (Closed)'
                else:
                    color = 'gray'
                    status = 'Open'
                    legend_name = 'Road (Open)'

                hover_text = f"<b>Road: {u} ↔ {v}</b><br>Distance: {distance:.1f} units<br>Status: {status}"

                # Draw road line
                fig.add_trace(go.Scatter(
                    x=[x0, x1],
                    y=[y0, y1],
                    mode='lines',
                    line=dict(width=2, color=color, dash='dot'),
                    hoverinfo='skip',
                    showlegend=False,
                    legendgroup=legend_name,
                ))

                # Add invisible midpoint for hover
                fig.add_trace(go.Scatter(
                    x=[mx],
                    y=[my],
                    mode='markers',
                    marker=dict(size=10, color=color, opacity=0),
                    hovertext=hover_text,
                    hoverinfo='text',
                    showlegend=False,
                    legendgroup=legend_name,
                ))

        # Add legend entries for roads
        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode='lines',
            line=dict(width=2, color='gray', dash='dot'),
            name='Road (Open)',
            showlegend=True,
        ))

        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode='lines',
            line=dict(width=2, color='red', dash='dot'),
            name='Road (Closed)',
            showlegend=True,
        ))

    def _draw_nodes(self, fig, energized_nodes):
        """Draw network nodes."""
        grid_source = self.env.scenario.grid_source if hasattr(self.env.scenario, 'grid_source') else None

        # Separate nodes by type
        energized_x, energized_y, energized_text = [], [], []
        deenergized_x, deenergized_y, deenergized_text = [], [], []
        substation_x, substation_y, substation_text = [], [], []

        for node in self.pos.keys():
            if node not in self.env.power_graph.nodes():
                continue

            x, y = self.pos[node]

            # Hover text with load info
            hover_text = f"<b>{node}</b>"
            if node in self.env.scenario.loads:
                load = self.env.scenario.loads[node]
                hover_text += f"<br>Load: {load.P:.0f}W, {load.Q:.0f}VAR"

            if grid_source and node == grid_source:
                substation_x.append(x)
                substation_y.append(y)
                substation_text.append(hover_text)
            elif node in energized_nodes:
                energized_x.append(x)
                energized_y.append(y)
                energized_text.append(hover_text)
            else:
                deenergized_x.append(x)
                deenergized_y.append(y)
                deenergized_text.append(hover_text)

        # Draw substation
        if substation_x:
            fig.add_trace(go.Scatter(
                x=substation_x, y=substation_y,
                mode='markers+text',
                marker=dict(size=25, color='gold', symbol='square',
                           line=dict(width=2, color='orange')),
                text=[self.env.scenario.grid_source],
                textposition='middle center',
                textfont=dict(size=12, color='black', family='Arial Black'),
                hovertext=substation_text,
                hoverinfo='text',
                showlegend=True,
                name='Substation',
            ))

        # Draw energized nodes
        if energized_x:
            node_labels = [self.pos_to_node(x, y) for x, y in zip(energized_x, energized_y)]
            fig.add_trace(go.Scatter(
                x=energized_x, y=energized_y,
                mode='markers+text',
                marker=dict(size=20, color='lightgreen',
                           line=dict(width=2, color='darkgreen')),
                text=node_labels,
                textposition='middle center',
                textfont=dict(size=10, color='black', family='Arial Black'),
                hovertext=energized_text,
                hoverinfo='text',
                showlegend=True,
                name='Energized Node',
            ))

        # Draw de-energized nodes
        if deenergized_x:
            node_labels = [self.pos_to_node(x, y) for x, y in zip(deenergized_x, deenergized_y)]
            fig.add_trace(go.Scatter(
                x=deenergized_x, y=deenergized_y,
                mode='markers+text',
                marker=dict(size=18, color='lightcoral',
                           line=dict(width=2, color='darkred')),
                text=node_labels,
                textposition='middle center',
                textfont=dict(size=10, color='black', family='Arial Black'),
                hovertext=deenergized_text,
                hoverinfo='text',
                showlegend=True,
                name='De-energized Node',
            ))

    def pos_to_node(self, x, y):
        """Find node name from position."""
        for node, (nx, ny) in self.pos.items():
            if abs(nx - x) < 0.1 and abs(ny - y) < 0.1:
                return node
        return ""

    def _draw_switches(self, fig):
        """Draw switch symbols at the midpoint of their edge, with offset for tie lines."""
        switch_x_closed, switch_y_closed, switch_text_closed = [], [], []
        switch_x_open, switch_y_open, switch_text_open = [], [], []

        for switch_name, switch in self.env.scenario.switches.items():
            edge = switch.edge
            is_closed = self.env.switch_states.get(switch_name, False)

            if edge[0] in self.pos and edge[1] in self.pos:
                x1, y1 = self.pos[edge[0]]
                x2, y2 = self.pos[edge[1]]

                # Calculate midpoint
                sx, sy = (x1 + x2) / 2, (y1 + y2) / 2

                # Check if this switch is on the N9-N15 tie line
                is_tie_line = (edge[0] == 'N9' and edge[1] == 'N15') or (edge[0] == 'N15' and edge[1] == 'N9')

                if is_tie_line:
                    # Offset switch to match the tie line position
                    tie_offset = 3.0
                    sy += tie_offset

                hover_text = f"<b>{switch_name}</b><br>{'CLOSED' if is_closed else 'OPEN'}"

                if is_closed:
                    switch_x_closed.append(sx)
                    switch_y_closed.append(sy)
                    switch_text_closed.append(hover_text)
                else:
                    switch_x_open.append(sx)
                    switch_y_open.append(sy)
                    switch_text_open.append(hover_text)

        if switch_x_closed:
            fig.add_trace(go.Scatter(
                x=switch_x_closed, y=switch_y_closed,
                mode='markers',
                marker=dict(size=10, color='limegreen', symbol='square',
                           line=dict(width=1, color='black')),
                hovertext=switch_text_closed,
                hoverinfo='text',
                showlegend=True,
                name='Switch (Closed)',
            ))

        if switch_x_open:
            fig.add_trace(go.Scatter(
                x=switch_x_open, y=switch_y_open,
                mode='markers',
                marker=dict(size=10, color='red', symbol='square',
                           line=dict(width=1, color='black')),
                hovertext=switch_text_open,
                hoverinfo='text',
                showlegend=True,
                name='Switch (Open)',
            ))

    def _draw_faults(self, fig):
        """Draw damage points at the midpoint of their edge, with offset for tie lines."""
        fault_x, fault_y, fault_text = [], [], []

        for dp_name, dp in self.env.scenario.damage_points.items():
            work_left = self.env.damage_work_left.get(dp_name, 0)
            if work_left <= 0:
                continue

            edge = dp.edge
            if edge[0] in self.pos and edge[1] in self.pos:
                x1, y1 = self.pos[edge[0]]
                x2, y2 = self.pos[edge[1]]

                # Calculate midpoint
                fx, fy = (x1 + x2) / 2, (y1 + y2) / 2

                # Check if this fault is on the N9-N15 tie line
                is_tie_line = (edge[0] == 'N9' and edge[1] == 'N15') or (edge[0] == 'N15' and edge[1] == 'N9')

                if is_tie_line:
                    # Offset fault to match the tie line position
                    tie_offset = 3.0
                    fy += tie_offset

                progress = 1.0 - (work_left / dp.demand)
                hover_text = f"<b>{dp_name}</b><br>Work: {work_left}/{dp.demand}<br>Progress: {progress*100:.0f}%"

                fault_x.append(fx)
                fault_y.append(fy)
                fault_text.append(hover_text)

        if fault_x:
            fig.add_trace(go.Scatter(
                x=fault_x, y=fault_y,
                mode='markers',
                marker=dict(size=15, color='red', symbol='x',
                           line=dict(width=2, color='darkred')),
                hovertext=fault_text,
                hoverinfo='text',
                showlegend=True,
                name='Fault',
            ))

    def _draw_agents(self, fig):
        """Draw repair crews and MPS."""
        rc_x, rc_y, rc_text = [], [], []
        mps_x, mps_y, mps_text = [], [], []

        for agent_name, state in self.env.agent_states.items():
            location = state['location']
            resources = state['resources']
            task = state['task']

            # Determine position
            if location[0] == 'NODE':
                node = location[1]
                if node in self.pos:
                    x, y = self.pos[node]
                    # Offset agents below node
                    y -= 0.8
                else:
                    continue
            elif location[0] == 'EDGE':
                edge = (location[1], location[2])
                pos_on_edge = location[3]
                if edge[0] in self.pos and edge[1] in self.pos:
                    x1, y1 = self.pos[edge[0]]
                    x2, y2 = self.pos[edge[1]]
                    edge_data = self.env.power_graph.get_edge_data(edge[0], edge[1])
                    if edge_data is None:
                        edge_data = self.env.power_graph.get_edge_data(edge[1], edge[0])
                    if edge_data:
                        t = pos_on_edge / edge_data['distance']
                        x = x1 + t * (x2 - x1)
                        y = y1 + t * (y2 - y1)
                    else:
                        continue
                else:
                    continue
            else:
                continue

            if agent_name.startswith('R'):
                crew = self.env.scenario.crews[agent_name]
                hover_text = f"<b>{agent_name}</b><br>Resources: {resources}<br>Speed: {crew.speed}<br>Task: {task}"
                rc_x.append(x)
                rc_y.append(y)
                rc_text.append(hover_text)
            else:
                mps = self.env.scenario.mps[agent_name]
                hover_text = f"<b>{agent_name}</b><br>Fuel: {resources}<br>Speed: {mps.speed}<br>Task: {task}"
                mps_x.append(x)
                mps_y.append(y)
                mps_text.append(hover_text)

        if rc_x:
            fig.add_trace(go.Scatter(
                x=rc_x, y=rc_y,
                mode='markers',
                marker=dict(size=12, color='blue', symbol='square',
                           line=dict(width=2, color='black')),
                hovertext=rc_text,
                hoverinfo='text',
                showlegend=True,
                name='Repair Crew',
            ))

        if mps_x:
            fig.add_trace(go.Scatter(
                x=mps_x, y=mps_y,
                mode='markers',
                marker=dict(size=14, color='purple', symbol='triangle-up',
                           line=dict(width=2, color='black')),
                hovertext=mps_text,
                hoverinfo='text',
                showlegend=True,
                name='Mobile Power Source',
            ))

    def show(self):
        """Show the current visualization."""
        self.update()

    def close(self):
        """Close visualization (no-op for Plotly)."""
        pass
