#pragma once

#include <vector>
#include <cstdint>

#include <foundation/PxTransform.h>

#include <geometry/PxTriangle.h>
#include <geometry/PxMeshQuery.h>
#include <geometry/PxHeightField.h>
#include <geometry/PxHeightFieldSample.h>
#include <geometry/PxHeightFieldGeometry.h>

namespace VoxelHeightField
{
    // The mesh of a heightfield as the GPU path takes it, in sample space:
    // one vertex per sample at (row, height, column), the triangles of the
    // cells that are not holes, then PhysX's query vertices as triangles of
    // three equal indices. PhysX tests those vertices on their own, so a
    // perimeter sample can count even where holes surround it. Returns false
    // when the samples cannot be read.
    inline bool BuildMesh(
        const physx::PxHeightFieldGeometry& Geometry,
        std::vector<float>& Vertices,
        std::vector<uint32_t>& Indices
    )
    {
        const physx::PxHeightField& Field = *Geometry.heightField;

        const uint32_t Rows = Field.getNbRows();

        const uint32_t Columns = Field.getNbColumns();

        const uint64_t Count = uint64_t(Rows) * Columns;

        const uint64_t Bytes = Count * sizeof(physx::PxHeightFieldSample);

        if (Bytes > UINT32_MAX)
            return false;

        std::vector<physx::PxHeightFieldSample> Samples(Count);

        if (Field.saveCells(Samples.data(), uint32_t(Bytes)) != Bytes)
            return false;

        // Samples that a triangle other than a hole uses.
        std::vector<bool> Referenced(Count);

        Vertices.resize(3 * Count);

        Indices.clear();

        Indices.reserve(6 * Count);

        for (uint32_t Row = 0; Row < Rows; ++Row)
        {
            for (uint32_t Column = 0; Column < Columns; ++Column)
            {
                const uint32_t Index = Row * Columns + Column;

                Vertices[3 * Index] = float(Row);

                Vertices[3 * Index + 1] = float(Samples[Index].height);

                Vertices[3 * Index + 2] = float(Column);

                // The last row and column of samples start no cell.
                if (Row + 1 == Rows || Column + 1 == Columns)
                    continue;

                for (const uint32_t Face : {2 * Index, 2 * Index + 1})
                {
                    if (Field.getTriangleMaterialIndex(Face) == physx::PxHeightFieldMaterial::eHOLE)
                        continue;

                    physx::PxTriangle Triangle;

                    physx::PxU32 Corners[3];

                    physx::PxMeshQuery::getTriangle(
                        Geometry,
                        physx::PxTransform(physx::PxIdentity),
                        Face,
                        Triangle,
                        Corners
                    );

                    for (const physx::PxU32 Corner : Corners)
                    {
                        Indices.push_back(Corner);

                        Referenced[Corner] = true;
                    }
                }
            }
        }

        // PhysX's isQueryVertex. With eNO_BOUNDARY_EDGES, a perimeter sample
        // counts when its own material is not a hole or a triangle other
        // than a hole uses it, which is what isSolidVertex finds there. Any
        // other sample counts when PhysX 3.4 set its collision vertex bit,
        // the high bit of materialIndex1.
        const bool bNoBoundaryEdges = Field.getFlags().isSet(physx::PxHeightFieldFlag::eNO_BOUNDARY_EDGES);

        for (uint32_t Index = 0; Index < Count; ++Index)
        {
            const uint32_t Row = Index / Columns;

            const uint32_t Column = Index % Columns;

            const bool bPerimeter = Row == 0 || Column == 0 || Row + 1 == Rows || Column + 1 == Columns;

            const physx::PxHeightFieldSample& Sample = Samples[Index];

            const bool bQueryVertex = bNoBoundaryEdges && bPerimeter ?
                Referenced[Index] || Sample.materialIndex0 != physx::PxHeightFieldMaterial::eHOLE :
                Sample.materialIndex1.isBitSet() != 0;

            if (bQueryVertex)
                Indices.insert(Indices.end(), 3, Index);
        }

        return true;
    }
}
