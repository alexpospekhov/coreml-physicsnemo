import Foundation

struct Control: Decodable {
    let h,w,ph,pw,overlap,boundary: Int
    let origins: [[Int]]
    let field,extra,offsets,extractGrad,fuseGrad,randomGrad: [Float]
}
let inputs = try JSONDecoder().decode([Control].self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))
var results = [[String:[Float]]]()
for c in inputs {
    let grid = try GridPatching2D(height: c.h, width: c.w, patchHeight: c.ph, patchWidth: c.pw,
                                  overlap: c.overlap, boundary: c.boundary)
    let patches = try grid.apply(c.field, batch: 2)
    let modified = zip(patches,c.offsets).map(+)
    let extra = RandomPatching2D.AdditionalField(c.extra, height: 3, width: 4)
    let back = try grid.applyBackward(c.extractGrad, batch: 2, channels: 3, additional: extra)
    let random = try RandomPatching2D(height: c.h, width: c.w, patchHeight: c.ph, patchWidth: c.pw,
                                      origins: c.origins.map { SIMD2($0[0],$0[1]) })
    let randomBack = try random.applyBackward(c.randomGrad, batch: 2, channels: 3, additional: extra)
    results.append(["randomInputGradient":randomBack.field, "randomAdditionalGradient":randomBack.additional,
                    "indices":grid.globalIndices.map(Float.init), "counts":grid.overlapCounts.map(Float.init),
                    "patches":try grid.apply(c.field, batch: 2, additional: extra),
                    "inputGradient":back.field, "additionalGradient":back.additional,
                    "patchGradient":try grid.fuseBackward(c.fuseGrad, batch: 2), "identity":try grid.fuse(patches, batch: 2),"modified":try grid.fuse(modified, batch: 2)])
}
print(String(decoding: try JSONEncoder().encode(results), as: UTF8.self))
