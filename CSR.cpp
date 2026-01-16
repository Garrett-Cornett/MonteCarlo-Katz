#include "CSR.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <vector>

std::vector<CSR::Edge> CSR::read_edge_list(const std::string& file_name){
    std::vector<Edge> edges;
    std::ifstream file(file_name);
    if (!file.is_open()) {
        fprintf(stderr,"Error opening file: %s\n", file_name.c_str());
        return edges;
    }

    std::string line;
    while (getline(file, line)) {
        std::istringstream iss(line);
        CSR::Edge edge;
        if (!(iss >> edge.start >> edge.end)) {
            fprintf(stderr,"Error reading edge from file: %s\n", file_name.c_str());
            continue;
        }
        // If there's a weight, read it; otherwise, default to 1
        if (!(iss >> edge.weight)) {
            edge.weight = 1.0;
        }
        edges.push_back(edge);
    }

    // Needs sorting before returning
    std::sort(edges.begin(), edges.end());
    file.close();
    return edges;
}

CSR::~CSR(){}

CSR::CSR(const std::string& file_name){
    std::vector<Edge> edge_list = read_edge_list(file_name);
    if(edge_list.empty()){
        fprintf(stderr,"No edges found in %s, verify file contents\n", file_name.c_str());
        exit(-1);
    }
    int max_node = 0;
    for(const auto& edge : edge_list){
        max_node = std::max({max_node, edge.start, edge.end});
    }
    edge_Number = 0;
    node_number = max_node + 1;
    row_offset.resize(node_number + 1, 0);

    for (const auto& edge : edge_list) {
        column_index.push_back(edge.end);
        weight_value.push_back(edge.weight);
        edge_Number++;
        row_offset[edge.start + 1]++;
    }

    for (int i = 1; i < node_number; i++) {
        row_offset[i + 1] += row_offset[i];
    }
}
