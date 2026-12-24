// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "PS5GeminiAgent",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(
            name: "PS5GeminiAgent",
            targets: ["PS5GeminiAgent"]
        )
    ],
    targets: [
        .target(
            name: "CLibChiaki",
            path: "Sources/CLibChiaki",
            publicHeadersPath: "include",
            cSettings: [
                .unsafeFlags([
                    "-I", "vendor/chiaki-ng/lib/include",
                    "-I", "vendor/chiaki-build/lib/include",
                    "-I", "vendor/chiaki-ng/third-party/nanopb",
                    "-I", "vendor/chiaki-build/lib/protobuf",
                    "-I", "/opt/homebrew/opt/openssl@3/include"
                ])
            ]
        ),
        .executableTarget(
            name: "PS5GeminiAgent",
            dependencies: ["CLibChiaki"],
            path: "Sources/PS5GeminiAgent",
            linkerSettings: [
                .linkedFramework("VideoToolbox"),
                .linkedFramework("CoreMedia"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("GameController"),
                .linkedFramework("SystemConfiguration"),
                .linkedFramework("SwiftUI"),
                .linkedFramework("JavaScriptCore"),
                .linkedFramework("Accelerate"),
                .linkedLibrary("z"),
                .unsafeFlags([
                    "-Xlinker", "-dead_strip",
                    "vendor/lib/libchiaki_all.a",
                    "-L/opt/homebrew/opt/openssl@3/lib",
                    "-lssl", "-lcrypto",
                    "-L/opt/homebrew/opt/json-c/lib",
                    "-ljson-c",
                    "-L/opt/homebrew/opt/miniupnpc/lib",
                    "-lminiupnpc",
                    "-L/opt/homebrew/opt/libnghttp2/lib",
                    "-lnghttp2",
                    "-L/opt/homebrew/opt/libevent/lib",
                    "-levent",
                    "-L/opt/homebrew/opt/opus/lib",
                    "-lopus",
                    "-Xlinker", "-rpath", "-Xlinker", "/opt/homebrew/opt/openssl@3/lib",
                    "-Xlinker", "-rpath", "-Xlinker", "/opt/homebrew/opt/json-c/lib",
                    "-Xlinker", "-rpath", "-Xlinker", "/opt/homebrew/opt/miniupnpc/lib",
                    "-Xlinker", "-rpath", "-Xlinker", "/opt/homebrew/opt/libnghttp2/lib",
                    "-Xlinker", "-rpath", "-Xlinker", "/opt/homebrew/opt/libevent/lib",
                    "-Xlinker", "-rpath", "-Xlinker", "/opt/homebrew/opt/opus/lib"
                ])
            ]
        ),
        .testTarget(
            name: "PS5GeminiAgentTests",
            dependencies: ["PS5GeminiAgent"],
            path: "Tests/PS5GeminiAgentTests",
            swiftSettings: [
                .unsafeFlags(["-F", "/Library/Developer/CommandLineTools/Library/Developer/Frameworks"])
            ],
            linkerSettings: [
                .unsafeFlags([
                    "-F", "/Library/Developer/CommandLineTools/Library/Developer/Frameworks",
                    "-Xlinker", "-rpath",
                    "-Xlinker", "/Library/Developer/CommandLineTools/Library/Developer/Frameworks",
                    "-Xlinker", "-rpath",
                    "-Xlinker", "/Library/Developer/CommandLineTools/Library/Developer/usr/lib"
                ])
            ]
        )
    ]
)
