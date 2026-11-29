Dynamic {
init:
    int n=0
loop:
    z=@warp(#pixel+@offset)*@scale+n
    n=n+1
bailout:
    n<@limit && @enabled && |z|<@bailout
final:
    if @mode==1
        #inside=true
    endif
default:
    xycenter=(1.5,-0.25)
    magnitude=2.0
    maxiter=73
    float param scale
        caption="Scale"
        hint="Scale the selected function's output"
        default=1.0
        min=0.1
        max=2.0
    endparam
    complex param offset
        caption="Offset"
        default=(0.0,0.0)
    endparam
    int param limit
        caption="Formula limit"
        default=10
        min=1
        max=100
    endparam
    bool param enabled
        caption="Continue orbit"
        default=true
    endparam
    int param mode
        caption="Output"
        enum="Orbit" "Solid"
        default="Orbit"
    endparam
    float param bailout
        default=4.0
    endparam
    complex func warp
        caption="Function"
        default=sin
    endfunc
}

Spin {
init:
    z=@warp(@seed)
    while @spin
    endwhile
bailout:
    false
default:
    xcenter=-1.25
    ycenter=0.5
    magn=1.75
    maxiter=31
    bool param spin
        default=true
    endparam
    complex param seed
        default=(0,0)
    endparam
    complex func warp
        default=sin
    endfunc
}

BadInteger {
init:
    z=1%@zero
bailout:
    false
default:
    int param zero
        default=0
    endparam
}

BadCounter {
bailout:
    false
final:
    #numiter=-1
}

InvalidView {
bailout:
    false
default:
    magnitude=0
}
