import Foundation
import MLX

public struct HEALPixRecurrence: Codable {
    public let kernel,presteps,deltaHours,resetHours:Int
    public init(kernel:Int=1,presteps:Int=1,deltaHours:Int=6,resetHours:Int=24) {
        self.kernel=kernel;self.presteps=presteps;self.deltaHours=deltaHours;self.resetHours=resetHours
    }
}

/// ConvNeXt encoder/decoder variant of the twelve-face weather U-Net.
public struct HEALPixUNetConfiguration: Codable {
    public let inputChannels,outputChannels,constants,forcing,inputTimes,outputTimes,expansion:Int
    public let widths,dilations:[Int]
    public let coupledChannels:Int?
    public let recurrence:HEALPixRecurrence?
    public init(inputChannels:Int,outputChannels:Int,constants:Int,forcing:Int,inputTimes:Int,outputTimes:Int,
                widths:[Int],dilations:[Int],expansion:Int=4,coupledChannels:Int=0,recurrence:HEALPixRecurrence?=nil) {
        self.recurrence=recurrence
        self.coupledChannels=coupledChannels
        self.inputChannels=inputChannels;self.outputChannels=outputChannels;self.constants=constants;self.forcing=forcing
        self.inputTimes=inputTimes;self.outputTimes=outputTimes;self.widths=widths;self.dilations=dilations;self.expansion=expansion
    }
}

public struct HEALPixUNetNetwork {
    public let configuration:HEALPixUNetConfiguration
    public let parameters,buffers:[String:MLXArray]
    private let firstChannels,stepTimes:Int

    public init(configuration c:HEALPixUNetConfiguration,state:[String:MLXArray]) throws {
        guard c.inputChannels>0,c.outputChannels>0,c.inputTimes>0,c.outputTimes>0,c.constants>=0,c.forcing>=0,
              c.outputTimes==1 || c.outputTimes.isMultiple(of:c.inputTimes),
              c.outputTimes<=c.inputTimes || c.inputChannels==c.outputChannels,c.expansion>0,
              !c.widths.isEmpty,c.widths.count<30,c.widths.count==c.dilations.count,
              c.widths.allSatisfy({$0>0 && $0<=Int(Int32.max)/max(c.expansion,2)}),c.dilations.allSatisfy({$0>0}) else {
            throw TrainingError("Invalid HEALPix U-Net configuration")
        }
        let limit=Int(Int32.max),coupled=c.coupledChannels ?? 0
        guard [c.inputChannels,c.outputChannels,c.inputTimes,c.outputTimes,c.constants,c.forcing,coupled,c.expansion].allSatisfy({$0<=limit}) else {
            throw TrainingError("HEALPix tensor dimensions exceed Int32")
        }
        guard coupled>=0,coupled==0 || (c.constants>0 && c.forcing>0) else {throw TrainingError("Coupling requires constants and forcing")}
        let combined=c.inputTimes*(c.inputChannels+c.forcing)+c.constants+coupled
        let times=min(c.inputTimes,c.outputTimes)
        guard combined<=limit,times*c.outputChannels<=limit else {throw TrainingError("HEALPix channel count exceeds Int32")}
        if let rec=c.recurrence {
            guard rec.kernel>0,rec.kernel<=limit,!rec.kernel.isMultiple(of:2),rec.presteps>=0,rec.presteps<=limit,
                  rec.deltaHours>0,rec.deltaHours<=limit,rec.resetHours>0,(rec.presteps+1)*c.inputTimes<=limit,
                  rec.presteps*c.inputTimes+max(c.inputTimes,c.outputTimes)<=limit,
                  c.constants>0 || c.forcing>0,c.inputChannels*c.inputTimes==c.outputChannels*times else {
                throw TrainingError("Invalid recurrent HEALPix residual or schedule")
            }
        }
        var shapes=[String:[Int]]()
        func conv(_ key:String,_ n:Int,_ m:Int,_ k:Int,transpose:Bool=false) {
            shapes[key+".weight"]=transpose ? [n,m,k,k] : [m,n,k,k];shapes[key+".bias"]=[m]
        }
        func block(_ key:String,_ n:Int,_ m:Int,_ hidden:Int) {
            if n != m {conv(key+".skip_module.layers.0",n,m,1)}
            conv(key+".convblock.0.layers.1",n,hidden,3);shapes[key+".convblock.1.cap"]=[]
            conv(key+".convblock.2.layers.1",hidden,hidden,3);shapes[key+".convblock.3.cap"]=[]
            conv(key+".convblock.4.layers.0",hidden,m,1)
        }
        for i in c.widths.indices {
            let m=c.widths[i]
            block("encoder.encoder.\(i).\(i==0 ? 0 : 1)",i==0 ? combined : c.widths[i-1],m,m*c.expansion)
        }
        let widths=Array(c.widths.reversed())
        for i in widths.indices {
            let n=widths[i],m=widths[min(i+1,widths.count-1)],key="decoder.decoder.\(i)"
            if i>0 {
                conv(key+".upsamp.upsampler.0.layers.0",n,n,2,transpose:true)
                shapes[key+".upsamp.upsampler.1.cap"]=[]
            }
            block(key+".conv",i==0 ? n : n*2,m,n*c.expansion)
            if let rec=c.recurrence {
                let suffix=rec.kernel==1 ? ".layers.0" : ".layers.1"
                conv(key+".recurrent.conv_gates"+suffix,2*m,2*m,rec.kernel)
                conv(key+".recurrent.conv_can"+suffix,2*m,m,rec.kernel)
            }
        }
        conv("decoder.output_layer.convblock.0.layers.0",c.widths[0],times*c.outputChannels,1)
        try GraphMLP.validate(state,layout:shapes)
        configuration=c;parameters=state.filter { !$0.key.hasSuffix(".cap") };buffers=state.filter {$0.key.hasSuffix(".cap")}
        firstChannels=combined;stepTimes=times
    }

    public func callAsFunction(_ prognostic:MLXArray,forcing:MLXArray?=nil,constants:MLXArray?=nil,coupled:MLXArray?=nil,
                               outputOnlyLast:Bool=false,replacing overrides:[String:MLXArray]=[:],
                               observeHidden:((Int,MLXArray)->Void)?=nil) throws -> MLXArray {
        let c=configuration
        guard prognostic.ndim==6,prognostic.dtype == .float32 else {throw TrainingError("Expected FP32 BF TCHW HEALPix prognostics")}
        let b=prognostic.dim(0),n=prognostic.dim(5),steps=max(1,c.outputTimes/c.inputTimes)
        let pre=c.recurrence?.presteps ?? 0
        guard prognostic.shape==[b,12,(1+pre)*c.inputTimes,c.inputChannels,n,n],n>0,n.isMultiple(of:1<<(c.widths.count-1)) else {
            throw TrainingError("Invalid HEALPix spatial or temporal input")
        }
        if c.forcing>0 {
            guard let forcing,forcing.shape==[b,12,(steps+pre)*c.inputTimes,c.forcing,n,n],forcing.dtype == .float32 else {throw TrainingError("Invalid HEALPix forcing")}
        } else if forcing != nil {throw TrainingError("Unexpected HEALPix forcing")}
        if c.constants>0 {
            guard let constants,constants.shape==[12,c.constants,n,n],constants.dtype == .float32 else {throw TrainingError("Invalid HEALPix constants")}
        } else if constants != nil {throw TrainingError("Unexpected HEALPix constants")}
        if let channels=c.coupledChannels,channels>0 {
            guard let coupled,coupled.shape==[steps+pre,b,channels,12,n,n],coupled.dtype == .float32 else {throw TrainingError("Invalid coupled fields")}
        } else if coupled != nil {throw TrainingError("Unexpected coupling")}
        for (k,v) in overrides {guard parameters[k]?.shape==v.shape,v.dtype == .float32 else {throw TrainingError("Invalid weight "+k)}}
        let p=parameters.merging(overrides){_,v in v}
        let halos=try c.widths.indices.map {try HEALPixHalo(side:n>>$0,padding:c.dilations[$0])}
        func conv(_ x:MLXArray,_ k:String,_ dilation:Int=1)->MLXArray {
            conv2d(x,p[k+".weight"]!.transposed(0,2,3,1),dilation:IntOrPair(dilation))+p[k+".bias"]!
        }
        func act(_ x:MLXArray,_ key:String)->MLXArray {
            let z=0.5*x*(1+erf(x*Float(1/sqrt(2.0)))),cap=buffers[key+".cap"]!
            return which(z .<= cap,z,cap)
        }
        func block(_ x:MLXArray,_ key:String,_ i:Int) throws -> MLXArray {
            func halo(_ v:MLXArray) throws -> MLXArray {try halos[i](v.transposed(0,3,1,2)).transposed(0,2,3,1)}
            let skip=p[key+".skip_module.layers.0.weight"]==nil ? x : conv(x,key+".skip_module.layers.0")
            let y=act(conv(try halo(x),key+".convblock.0.layers.1",c.dilations[i]),key+".convblock.1")
            let z=act(conv(try halo(y),key+".convblock.2.layers.1",c.dilations[i]),key+".convblock.3")
            return skip+conv(z,key+".convblock.4.layers.0")
        }
        var memory=[Int:MLXArray](),recurrentHalos=[Int:HEALPixHalo]()
        if let rec=c.recurrence,rec.kernel>1 {
            for level in c.widths.indices {recurrentHalos[level]=try HEALPixHalo(side:n>>level,padding:rec.kernel/2)}
        }
        func pass(_ field:MLXArray,step:Int,couplingStep:Int) throws -> MLXArray {
            var channels=[field.reshaped([b,12,c.inputTimes*c.inputChannels,n,n])]
            if let forcing {channels.append(forcing[0...,0...,(step*c.inputTimes)..<((step+1)*c.inputTimes)].reshaped([b,12,c.inputTimes*c.forcing,n,n]))}
            if let constants {channels.append(broadcast(constants,to:[b,12,c.constants,n,n]))}
            if let coupled {
                guard couplingStep<coupled.dim(0) else {throw TrainingError("Unavailable HEALPix coupling history")}
                channels.append(coupled[couplingStep].transposed(0,2,1,3,4))
            }
            var x=concatenated(channels,axis:2).reshaped([b*12,firstChannels,n,n]).transposed(0,2,3,1)
            var skips=[MLXArray]()
            for i in c.widths.indices {
                if i>0 {let size=x.dim(1)/2;x=x.reshaped([b*12,size,2,size,2,x.dim(3)]).mean(axes:[2,4])}
                x=try block(x,"encoder.encoder.\(i).\(i==0 ? 0 : 1)",i);skips.append(x)
            }
            for i in c.widths.indices {
                let key="decoder.decoder.\(i)",level=c.widths.count-1-i
                if i>0 {
                    let k=key+".upsamp.upsampler.0.layers.0"
                    let up=convTransposed2d(x,p[k+".weight"]!.transposed(1,2,3,0),stride:2)+p[k+".bias"]!
                    x=concatenated([act(up,key+".upsamp.upsampler.1"),skips[level]],axis:3)
                }
                x=try block(x,key+".conv",level)
                if let rec=c.recurrence {
                    let old=memory[i] ?? MLXArray.zeros(like:x)
                    func gate(_ v:MLXArray,_ name:String) throws -> MLXArray {
                        let base=key+".recurrent."+name+".layers."
                        if rec.kernel==1 {return conv(v,base+"0")}
                        guard let halo=recurrentHalos[level] else {throw TrainingError("Missing recurrent halo")}
                        return conv(try halo(v.transposed(0,3,1,2)).transposed(0,2,3,1),base+"1")
                    }
                    let both=try gate(concatenated([x,old],axis:3),"conv_gates")
                    let gates=split(both,parts:2,axis:3),reset=sigmoid(gates[0]),update=sigmoid(gates[1])
                    let candidate=tanh(try gate(concatenated([x,reset*old],axis:3),"conv_can"))
                    let next=(1-update)*old+update*candidate
                    memory[i]=next;observeHidden?(i,next.transposed(0,3,1,2));x=x+next
                }
            }
            let decoded=conv(x,"decoder.output_layer.convblock.0.layers.0").transposed(0,3,1,2)
                .reshaped([b,12,stepTimes,c.outputChannels,n,n])
            return c.recurrence==nil ? decoded : decoded+field.reshaped(decoded.shape)
        }
        func history(_ i:Int)->MLXArray {prognostic[0...,0...,(i*c.inputTimes)..<((i+1)*c.inputTimes)]}
        var last=history(pre),outputs=[MLXArray]()
        for step in 0..<steps {
            if let rec=c.recurrence,(step*c.inputTimes*rec.deltaHours).isMultiple(of:rec.resetHours) {
                memory.removeAll(keepingCapacity:true)
                for j in 0..<pre {
                    if step<pre {
                        guard step+j<=pre else {throw TrainingError("Unavailable HEALPix warm-up history")}
                        _=try pass(history(step+j),step:step+j,couplingStep:j)
                    } else {
                        let s=step-pre+j,index=s==0 ? outputs.count-1 : s-1
                        _=try pass(outputs[index],step:s+1,couplingStep:step+pre-j)
                    }
                }
            }
            last=try pass(last,step:step+pre,couplingStep:step+pre)
            if !outputOnlyLast || pre>0 {outputs.append(last)}
        }
        return outputOnlyLast ? last : concatenated(outputs,axis:2)
    }
}
