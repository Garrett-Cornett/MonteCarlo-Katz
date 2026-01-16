#pragma once

#include <iostream>
#include <vector>

class CSR
{
private:
    typedef int nodeIndex;
    std::vector<nodeIndex> row_offset;
    std::vector<nodeIndex> column_index;
    std::vector<double> weight_value;
    unsigned long long edge_Number;
    unsigned long node_number;
    struct Edge{
        int start;
        int end;
        double weight;

        // Comparison operator for sort
        bool operator<(const Edge& other) const{
            if(start < other.start) return true;
            if(start > other.start) return false;
            return end < other.end;
        }
    };
    std::vector<Edge> read_edge_list(const std::string& file_name);

public:
    CSR(const std::string& file_name);
    ~CSR();
    std::vector<nodeIndex> get_row_offset(){return row_offset;}
    std::vector<nodeIndex> get_column_index(){return column_index;}
    std::vector<double> get_edge_weights(){return weight_value;}
    unsigned long long get_edge_count(){return edge_Number;}
    unsigned long get_node_count(){return node_number;}
};